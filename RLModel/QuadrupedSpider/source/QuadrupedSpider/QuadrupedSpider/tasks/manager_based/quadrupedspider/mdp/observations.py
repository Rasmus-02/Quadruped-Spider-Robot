# Copyright (c) 2022-2026, The Isaac Lab Project Developers
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor, RayCaster
from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_apply_yaw

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


FOOT_BODY_NAMES = ("Tibia_1", "Tibia_2", "Tibia_3", "Tibia_4")
UNDESIRED_BODY_NAMES = ("base_link", "Femur_1", "Femur_2", "Femur_3", "Femur_4")
FOOT_SCAN_RADII = (0.08, 0.16, 0.26, 0.36, 0.48)
FOOT_SCAN_COUNTS = (6, 8, 10, 12, 16)
NUM_FOOT_SAMPLES = sum(FOOT_SCAN_COUNTS)  # 52 per foot, 208 total


def _ordered_sensor_body_ids(sensor: ContactSensor, names: tuple[str, ...]) -> list[int]:
    cache = getattr(sensor, "_ordered_body_ids_cache", None)
    if cache is None:
        cache = {}
        sensor._ordered_body_ids_cache = cache

    if names not in cache:
        body_names = sensor.body_names
        missing = [name for name in names if name not in body_names]
        if missing:
            raise ValueError(f"Missing contact sensor bodies {missing}. Available: {body_names}")
        cache[names] = [body_names.index(name) for name in names]

    return cache[names]


def foot_contact_states(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 1.0,
) -> torch.Tensor:
    """Return binary contact indicators for the selected foot bodies."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    body_ids = _ordered_sensor_body_ids(sensor, FOOT_BODY_NAMES)
    forces = sensor.data.net_forces_w[:, body_ids]
    return (torch.linalg.vector_norm(forces, dim=-1) > threshold).to(forces.dtype)


def foot_contact_forces(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    scale: float = 0.02,
) -> torch.Tensor:
    """Return scaled per-foot contact forces expressed in the robot base frame."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    robot = env.scene["robot"]
    body_ids = _ordered_sensor_body_ids(sensor, FOOT_BODY_NAMES)
    forces_w = sensor.data.net_forces_w[:, body_ids]
    base_quat_w = robot.data.root_quat_w[:, None, :].expand(-1, forces_w.shape[1], -1)
    forces_b = quat_apply_inverse(base_quat_w.reshape(-1, 4), forces_w.reshape(-1, 3))
    return forces_b.view(env.num_envs, -1) * scale


def undesired_contact_states(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    threshold: float = 1.0,
) -> torch.Tensor:
    """Return binary contact indicators for the selected chassis and femur bodies."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    body_ids = _ordered_sensor_body_ids(sensor, UNDESIRED_BODY_NAMES)
    forces = sensor.data.net_forces_w[:, body_ids]
    return (torch.linalg.vector_norm(forces, dim=-1) > threshold).to(forces.dtype)


def _randomization_cache(env: ManagerBasedRLEnv, name: str, shape: tuple[int, ...], description: str) -> torch.Tensor:
    cache = getattr(env, name, None)
    if cache is not None:
        return cache
    if not hasattr(env, "observation_manager"):
        return torch.zeros(shape, device=env.device)
    raise RuntimeError(f"{description} cache is unavailable; its randomization event did not run.")


def foot_friction(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Return cached per-foot static friction coefficients."""
    return _randomization_cache(env, "_foot_friction", (env.num_envs, 4), "Foot friction")


def base_mass_offset(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Return cached randomized payload mass offset on the base link."""
    return _randomization_cache(env, "_base_mass_offset", (env.num_envs, 1), "Base mass")


def external_wrench(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Return the cached base-frame external force and torque on the chassis."""
    return _randomization_cache(env, "_external_wrench_b", (env.num_envs, 6), "External wrench")


def foot_air_time(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Return current swing duration for each selected foot."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    if sensor.data.current_air_time is None:
        raise RuntimeError("Foot air time requires ContactSensorCfg(track_air_time=True).")
    body_ids = _ordered_sensor_body_ids(sensor, FOOT_BODY_NAMES)
    return sensor.data.current_air_time[:, body_ids]


def _height_grid_shape(sensor: RayCaster) -> tuple[int, int, float, float, float]:
    size_x, size_y = sensor.cfg.pattern_cfg.size
    resolution = sensor.cfg.pattern_cfg.resolution
    num_x = round(size_x / resolution) + 1
    num_y = round(size_y / resolution) + 1
    if sensor.num_rays != num_x * num_y:
        raise ValueError(
            f"Expected a regular {num_x}x{num_y} height grid ({num_x * num_y} rays), "
            f"got {sensor.num_rays} rays."
        )
    return num_x, num_y, size_x, size_y, resolution


def _foot_scan_offsets(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Create the 52-point concentric ring pattern around one foot."""
    rings = []
    for radius, count in zip(FOOT_SCAN_RADII, FOOT_SCAN_COUNTS):
        angles = torch.arange(count, device=device, dtype=dtype) * (2.0 * torch.pi / count)
        rings.append(torch.stack((radius * torch.cos(angles), radius * torch.sin(angles)), dim=-1))
    return torch.cat(rings, dim=0)


def _get_foot_tip_positions_w(env: ManagerBasedRLEnv, robot_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Compute world-space 3D positions of the 4 foot tips from the terminal tibia links."""
    robot = env.scene[robot_cfg.name]
    if not hasattr(env, "_foot_body_ids"):
        body_names = robot.data.body_names
        missing = [name for name in FOOT_BODY_NAMES if name not in body_names]
        if missing:
            raise ValueError(f"Missing terminal leg bodies {missing}. Available: {body_names}")
        env._foot_body_ids = [body_names.index(name) for name in FOOT_BODY_NAMES]

    tibia_pos_w = robot.data.body_pos_w[:, env._foot_body_ids, :]
    tibia_quat_w = robot.data.body_quat_w[:, env._foot_body_ids, :]
    num_envs = tibia_pos_w.shape[0]
    num_feet = len(FOOT_BODY_NAMES)

    # Project from the knee/tibia origin down to the spherical foot tip
    if not hasattr(env, "_foot_tip_offset_local"):
        env._foot_tip_offset_local = torch.tensor(
            [0.0, 0.0, -0.225], device=tibia_pos_w.device, dtype=tibia_pos_w.dtype
        ).view(1, 1, 3)
    tip_offset_local = env._foot_tip_offset_local.expand(num_envs, num_feet, 3)
    tip_offset_w = quat_apply(tibia_quat_w.reshape(-1, 4), tip_offset_local.reshape(-1, 3)).view(num_envs, num_feet, 3)
    return tibia_pos_w + tip_offset_w


def foot_height_sample_positions(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner"),
    xy_noise: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return world XYZ coordinates (N, 208, 3) for the 4x52 foot-centered scan points."""
    sensor: RayCaster = env.scene.sensors[sensor_cfg.name]
    foot_tips_w = _get_foot_tip_positions_w(env, robot_cfg)
    num_envs, num_feet, _ = foot_tips_w.shape

    local_offsets = _foot_scan_offsets(foot_tips_w.device, foot_tips_w.dtype)
    offsets_2d = local_offsets[None, None, :, :].expand(num_envs, num_feet, NUM_FOOT_SAMPLES, 2)
    if xy_noise is not None:
        offsets_2d = offsets_2d + xy_noise

    offsets_3d = torch.cat((offsets_2d, torch.zeros_like(offsets_2d[..., :1])), dim=-1)
    sample_quats = sensor.data.quat_w[:, None, None, :].expand(num_envs, num_feet, NUM_FOOT_SAMPLES, 4)
    rotated_offsets = quat_apply_yaw(sample_quats.reshape(-1, 4), offsets_3d.reshape(-1, 3)).view(
        num_envs, num_feet, NUM_FOOT_SAMPLES, 3
    )[..., :2]

    sample_xy_w = foot_tips_w[:, :, None, :2] + rotated_offsets
    sample_z_w = foot_tips_w[:, :, None, 2].expand(num_envs, num_feet, NUM_FOOT_SAMPLES)
    return torch.cat((sample_xy_w, sample_z_w.unsqueeze(-1)), dim=-1).view(num_envs, num_feet * NUM_FOOT_SAMPLES, 3)


def _sample_grid_at_world_xy(
    env: ManagerBasedRLEnv,
    sensor: RayCaster,
    world_z_grid: torch.Tensor,
    valid_grid: torch.Tensor,
    sample_xy_w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bilinearly sample a (N, num_y, num_x) world-Z elevation grid at arbitrary (N, P, 2) world XY coordinates."""
    num_x, num_y, size_x, size_y, resolution = _height_grid_shape(sensor)
    ray_starts_w = sensor._ray_starts_w
    yaw_quat = sensor.data.quat_w
    yaw = torch.atan2(
        2.0 * (yaw_quat[:, 0] * yaw_quat[:, 3] + yaw_quat[:, 1] * yaw_quat[:, 2]),
        1.0 - 2.0 * (yaw_quat[:, 2].square() + yaw_quat[:, 3].square()),
    )
    cos_yaw = torch.cos(yaw)[:, None]
    sin_yaw = torch.sin(yaw)[:, None]

    start_delta = ray_starts_w[..., :2] - sensor.data.pos_w[:, None, :2]
    start_local_x = cos_yaw * start_delta[..., 0] + sin_yaw * start_delta[..., 1]
    start_local_y = -sin_yaw * start_delta[..., 0] + cos_yaw * start_delta[..., 1]
    origin_x = start_local_x.min(dim=1, keepdim=True).values
    origin_y = start_local_y.min(dim=1, keepdim=True).values

    delta_w = sample_xy_w - sensor.data.pos_w[:, None, :2]
    local_x = cos_yaw * delta_w[..., 0] + sin_yaw * delta_w[..., 1]
    local_y = -sin_yaw * delta_w[..., 0] + cos_yaw * delta_w[..., 1]

    grid_x = (2.0 * (local_x - origin_x) / (resolution * (num_x - 1))) - 1.0
    grid_y = (2.0 * (local_y - origin_y) / (resolution * (num_y - 1))) - 1.0
    grid = torch.stack((grid_x, grid_y), dim=-1).unsqueeze(2)

    sampled_z = F.grid_sample(
        world_z_grid.unsqueeze(1),
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )[:, 0, :, 0]
    sampled_valid = F.grid_sample(
        valid_grid.to(world_z_grid.dtype).unsqueeze(1),
        grid,
        mode="nearest",
        padding_mode="zeros",
        align_corners=True,
    )[:, 0, :, 0] > 0.5
    return sampled_z, sampled_valid


def foot_height_scan(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    offset: float = 0.225,
) -> torch.Tensor:
    """Noiseless 208-D (4x52) foot-centered height scan."""
    sensor: RayCaster = env.scene.sensors[sensor_cfg.name]
    num_x, num_y, _, _, _ = _height_grid_shape(sensor)

    hits_w = sensor.data.ray_hits_w
    valid_grid = torch.isfinite(hits_w).all(dim=-1).view(env.num_envs, num_y, num_x)
    surface_z = torch.where(valid_grid.view(env.num_envs, -1), hits_w[..., 2], torch.zeros_like(hits_w[..., 2]))

    sample_pos_w = foot_height_sample_positions(env, robot_cfg, sensor_cfg)
    sample_xy_w = sample_pos_w[..., :2]

    sampled_z, sampled_valid = _sample_grid_at_world_xy(
        env, sensor, surface_z.view(env.num_envs, num_y, num_x), valid_grid, sample_xy_w
    )

    heights = sensor.data.pos_w[:, 2, None] - sampled_z - offset
    heights = torch.where(sampled_valid, heights, torch.ones_like(heights))
    return torch.nan_to_num(heights, nan=1.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)


def _ensure_student_noise_state(env: ManagerBasedRLEnv) -> None:
    if not hasattr(env, "_episodic_foot_noise_xy"):
        env._episodic_foot_noise_xy = torch.zeros((env.num_envs, 4, 1, 2), device=env.device)
    if not hasattr(env, "_episodic_foot_noise_z"):
        env._episodic_foot_noise_z = torch.zeros((env.num_envs, 4, 1), device=env.device)
    if not hasattr(env, "_episodic_noise_mode"):
        env._episodic_noise_mode = torch.zeros((env.num_envs, 1, 1), dtype=torch.long, device=env.device)
    if not hasattr(env, "_student_scan_validity"):
        env._student_scan_validity = torch.zeros(
            (env.num_envs, 4 * NUM_FOOT_SAMPLES), dtype=torch.bool, device=env.device
        )
    if not hasattr(env, "_student_scan_validity_step"):
        env._student_scan_validity_step = -1
    if not hasattr(env, "_blackout_steps_left"):
        env._blackout_steps_left = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)


def student_scan_validity(env: ManagerBasedRLEnv) -> torch.Tensor:
    _ensure_student_noise_state(env)
    if env._student_scan_validity_step != int(env.common_step_counter):
        raise RuntimeError("Student scan validity must be evaluated after corrupted_height_scan.")
    return env._student_scan_validity.to(dtype=torch.float32)


def student_scan_noise_mode(env: ManagerBasedRLEnv) -> torch.Tensor:
    _ensure_student_noise_state(env)
    return env._episodic_noise_mode[:, 0, 0].to(dtype=torch.float32).unsqueeze(-1)


def reset_exteroception_noise(env: ManagerBasedRLEnv, env_ids: torch.Tensor | None = None) -> None:
    """Resample episodic scan noise mode and per-foot XY/Z offsets."""
    _ensure_student_noise_state(env)
    if env_ids is None:
        ids = torch.arange(env.num_envs, device=env.device)
    else:
        ids = env_ids.to(device=env.device, dtype=torch.long)
    if ids.numel() == 0:
        return

    env._blackout_steps_left[ids] = 0

    # Select 60% nominal (0), 30% offset (1), 10% noisy (2) per episode
    n = ids.numel()
    r = torch.rand((n, 1, 1), device=env.device)
    modes = torch.where(r < 0.60, 0, torch.where(r < 0.90, 1, 2))
    env._episodic_noise_mode[ids] = modes

    # z6 (episodic XY std): nominal 0.01-0.02 m, offset 0.05 m, noisy 0.15-0.30 m.
    z6_uniform = torch.rand((n, 1, 1), device=env.device)
    z6_nominal = 0.01 + 0.01 * z6_uniform
    z6_noisy = 0.15 + 0.15 * z6_uniform
    z6 = torch.where(modes == 0, z6_nominal, torch.where(modes == 1, 0.05, z6_noisy)).unsqueeze(-1)
    env._episodic_foot_noise_xy[ids] = torch.randn((n, 4, 1, 2), device=env.device) * z6

    # z7 (episodic Z std): nominal 0.005 m, offset 0.08-0.12 m, noisy 0.10-0.15 m.
    z7_uniform = torch.rand((n, 1, 1), device=env.device)
    z7_offset = 0.08 + 0.04 * z7_uniform
    z7_noisy = 0.10 + 0.05 * z7_uniform
    z7 = torch.where(modes == 0, 0.005, torch.where(modes == 1, z7_offset, z7_noisy))
    env._episodic_foot_noise_z[ids] = torch.randn((n, 4, 1), device=env.device) * z7


def corrupted_height_scan(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    offset: float = 0.225,
    noise_std: float = 0.005,
    dropout_prob: float = 0.03,
    blackout_prob: float = 0.005,
    blackout_duration_steps: tuple[int, int] = (25, 100),
    outlier_prob: float = 0.03,
) -> torch.Tensor:
    """Height scan corruption with separate ray dropouts, blackouts, and Gaussian outliers."""
    sensor: RayCaster = env.scene.sensors[sensor_cfg.name]
    num_x, num_y, _, _, _ = _height_grid_shape(sensor)
    _ensure_student_noise_state(env)

    # Clean mode for diagnostic visualization (--disable_scan_corruption)
    if noise_std <= 0.0 and dropout_prob <= 0.0 and blackout_prob <= 0.0 and outlier_prob <= 0.0:
        env._blackout_steps_left.zero_()
        clean_scan = foot_height_scan(env, sensor_cfg, robot_cfg, offset=offset)
        hits_w = sensor.data.ray_hits_w
        valid_grid = torch.isfinite(hits_w).all(dim=-1).view(env.num_envs, num_y, num_x)
        sample_pos_w = foot_height_sample_positions(env, robot_cfg, sensor_cfg)
        _, sample_valid = _sample_grid_at_world_xy(
            env,
            sensor,
            torch.where(valid_grid, hits_w[..., 2].view(env.num_envs, num_y, num_x), 0.0),
            valid_grid,
            sample_pos_w[..., :2],
        )
        env._student_scan_validity = sample_valid
        env._student_scan_validity_step = int(env.common_step_counter)
        return clean_scan

    num_envs = env.num_envs
    device = env.device
    modes = env._episodic_noise_mode  # (N, 1, 1): 0=nominal, 1=offset, 2=noisy

    z0 = 0.004
    z1 = torch.where(modes == 2, 0.10, noise_std)
    z2 = torch.where(modes == 2, 0.10, 0.01)
    # z3 (per-step foot Z std) keeps nominal and offset modes steady.
    z3_nominal = 0.005 + 0.005 * torch.rand((num_envs, 1, 1), device=device)
    z3_offset = 0.01 + 0.02 * torch.rand((num_envs, 1, 1), device=device)
    z3 = torch.where(modes == 0, z3_nominal, torch.where(modes == 1, z3_offset, 0.30))
    z4 = torch.where(modes == 0, 0.03, torch.where(modes == 1, 0.10, 0.30))
    z5 = torch.where(modes == 2, 0.30, outlier_prob)

    # XY perturbations: eps_px, eps_py ~ N(0, z0); eps_fx, eps_fy ~ N(0, z2); w_x, w_y ~ N(0, z6)
    eps_p_xy = torch.randn((num_envs, 4, NUM_FOOT_SAMPLES, 2), device=device) * z0
    eps_f_xy = torch.randn((num_envs, 4, 1, 2), device=device) * z2.unsqueeze(-1)
    total_xy_noise = eps_p_xy + eps_f_xy + env._episodic_foot_noise_xy

    # Sample terrain for the student's noisy scan.
    hits_w = sensor.data.ray_hits_w
    valid_grid = torch.isfinite(hits_w).all(dim=-1).view(num_envs, num_y, num_x)
    surface_z = torch.where(valid_grid.view(num_envs, -1), hits_w[..., 2], torch.zeros_like(hits_w[..., 2]))

    perturbed_pos_w = foot_height_sample_positions(env, robot_cfg, sensor_cfg, xy_noise=total_xy_noise)
    sampled_z, sampled_valid = _sample_grid_at_world_xy(
        env, sensor, surface_z.view(num_envs, num_y, num_x), valid_grid, perturbed_pos_w[..., :2]
    )

    heights = (sensor.data.pos_w[:, 2, None] - sampled_z - offset).view(num_envs, 4, NUM_FOOT_SAMPLES)

    # Z perturbations: eps_pz ~ N(0, z1); eps_fz ~ N(0, z3); w_z ~ N(0, z7); outlier ~ N(0, z4) w.p. z5
    eps_pz = torch.randn((num_envs, 4, NUM_FOOT_SAMPLES), device=device) * z1
    eps_fz = torch.randn((num_envs, 4, 1), device=device) * z3
    outlier_mask = torch.rand((num_envs, 4, NUM_FOOT_SAMPLES), device=device) < z5
    eps_outlier = torch.where(
        outlier_mask,
        torch.randn((num_envs, 4, NUM_FOOT_SAMPLES), device=device) * z4,
        torch.zeros((num_envs, 4, NUM_FOOT_SAMPLES), device=device),
    )

    heights = heights + eps_pz + eps_fz + env._episodic_foot_noise_z + eps_outlier
    heights = heights.view(num_envs, 4 * NUM_FOOT_SAMPLES)
    heights = torch.where(sampled_valid, heights, torch.ones_like(heights))
    scan_validity = sampled_valid

    if blackout_prob > 0.0:
        min_steps, max_steps = blackout_duration_steps
        if min_steps < 1 or max_steps < min_steps:
            raise ValueError(f"Invalid blackout duration range: {blackout_duration_steps}")
        countdown = env._blackout_steps_left
        triggered = (countdown == 0) & (torch.rand((num_envs,), device=device) < blackout_prob)
        durations = torch.randint(min_steps, max_steps + 1, (num_envs,), device=device)
        countdown = torch.where(triggered, durations, countdown)
        blackout = (countdown > 0).unsqueeze(-1)
        env._blackout_steps_left = torch.clamp(countdown - 1, min=0)
        heights = torch.where(blackout, torch.ones_like(heights), heights)
        scan_validity = scan_validity & ~blackout
    else:
        env._blackout_steps_left.zero_()

    if dropout_prob > 0.0:
        dropout = torch.rand_like(heights) < dropout_prob
        heights = torch.where(dropout, torch.ones_like(heights), heights)
        scan_validity = scan_validity & ~dropout

    env._student_scan_validity = scan_validity
    env._student_scan_validity_step = int(env.common_step_counter)
    return torch.nan_to_num(heights, nan=1.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)
