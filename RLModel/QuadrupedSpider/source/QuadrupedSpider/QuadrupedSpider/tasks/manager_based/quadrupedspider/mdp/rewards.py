# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor, RayCaster
from isaaclab.utils.math import quat_apply, wrap_to_pi

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def joint_pos_target_l2(env: ManagerBasedRLEnv, target: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize joint position deviation from a target value."""
    # extract the used quantities (to enable type-hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    # wrap the joint positions to (-pi, pi)
    joint_pos = wrap_to_pi(asset.data.joint_pos[:, asset_cfg.joint_ids])
    # compute the reward
    return torch.sum(torch.square(joint_pos - target), dim=1)


def joint_rms_effort_above_continuous_limit(
    env: ManagerBasedRLEnv,
    limit: float,
    asset_cfg: SceneEntityCfg,
    tau_window_s: float = 1.5,
) -> torch.Tensor:
    """Penalize sustained RMS joint efforts that exceed a continuous thermal limit."""
    asset = env.scene[asset_cfg.name]
    effort_sq = torch.square(asset.data.applied_torque)

    if not hasattr(env, "_torque_sq_ema") or env._torque_sq_ema.shape != effort_sq.shape:
        env._torque_sq_ema = effort_sq.clone()
    else:
        reset_mask = (env.episode_length_buf <= 1).unsqueeze(-1)
        alpha = env.step_dt / (tau_window_s + env.step_dt)
        ema = (1.0 - alpha) * env._torque_sq_ema + alpha * effort_sq
        env._torque_sq_ema = torch.where(reset_mask, effort_sq, ema)

    excess_sq = torch.clamp(env._torque_sq_ema - (limit ** 2), min=0.0)
    return torch.sum(excess_sq, dim=-1)


def belly_clearance_band(
    env: ManagerBasedRLEnv,
    min_clearance: float,
    max_clearance: float,
    chassis_radius: float = 0.25,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("height_scanner"),
) -> torch.Tensor:
    """Penalize belly/LiDAR proximity to terrain while allowing upward lift."""
    asset: Articulation = env.scene[asset_cfg.name]
    sensor: RayCaster = env.scene.sensors[sensor_cfg.name]
    hits_w = sensor.data.ray_hits_w
    scanner_xy = sensor.data.pos_w[:, None, :2]
    within_chassis = torch.sum(torch.square(hits_w[..., :2] - scanner_xy), dim=-1) <= chassis_radius**2
    valid_hits = torch.isfinite(hits_w).all(dim=-1) & within_chassis
    has_hit = valid_hits.any(dim=-1)

    max_ground_z = torch.where(valid_hits, hits_w[..., 2], -1e6).max(dim=-1).values
    clearance = asset.data.root_pos_w[:, 2] - max_ground_z

    too_low = torch.clamp(min_clearance - clearance, min=0.0)
    too_high = torch.clamp(clearance - max_clearance, min=0.0)
    penalty = too_low + 4.0 * torch.square(too_low) + 0.25 * torch.square(too_high)
    return torch.where(has_hit, penalty, torch.zeros_like(penalty))


def feet_slide(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize foot-tip planar velocity while the corresponding tibia is in contact."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    asset: Articulation = env.scene[asset_cfg.name]

    if not hasattr(env, "_feet_slide_ids"):
        body_names = ("Tibia_1", "Tibia_2", "Tibia_3", "Tibia_4")
        sensor_names = contact_sensor.body_names
        asset_names = asset.data.body_names
        missing_sensor = [name for name in body_names if name not in sensor_names]
        missing_asset = [name for name in body_names if name not in asset_names]
        if missing_sensor or missing_asset:
            raise ValueError(
                f"Missing tibia bodies for feet_slide: sensor missing={missing_sensor}, articulation missing={missing_asset}."
            )
        env._feet_slide_ids = (
            [sensor_names.index(name) for name in body_names],
            [asset_names.index(name) for name in body_names],
        )

    sensor_body_ids, asset_body_ids = env._feet_slide_ids
    contacts = (
        contact_sensor.data.net_forces_w_history[:, :, sensor_body_ids, :]
        .norm(dim=-1)
        .max(dim=1)[0]
        > 1.0
    )
    body_lin_vel_w = asset.data.body_link_lin_vel_w[:, asset_body_ids, :]
    body_ang_vel_w = asset.data.body_link_ang_vel_w[:, asset_body_ids, :]
    body_quat_w = asset.data.body_link_quat_w[:, asset_body_ids, :]
    if not hasattr(env, "_feet_slide_tip_offset"):
        env._feet_slide_tip_offset = torch.tensor(
            [0.0, 0.0, -0.225], device=body_lin_vel_w.device, dtype=body_lin_vel_w.dtype
        ).view(1, 1, 3)
    tip_offset_local = env._feet_slide_tip_offset.expand_as(body_lin_vel_w)
    tip_offset_w = quat_apply(body_quat_w.reshape(-1, 4), tip_offset_local.reshape(-1, 3)).view_as(body_lin_vel_w)
    tip_velocity_w = body_lin_vel_w + torch.cross(body_ang_vel_w, tip_offset_w, dim=-1)
    return torch.sum(tip_velocity_w[..., :2].norm(dim=-1) * contacts, dim=1)


def stand_still_missing_contacts(
    env: ManagerBasedRLEnv,
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    lin_threshold: float = 0.05,
    ang_threshold: float = 0.05,
    contact_threshold: float = 1.0,
) -> torch.Tensor:
    """Penalize lifted feet when the robot is commanded to stand still."""
    cmd = env.command_manager.get_command(command_name)
    is_standing = (torch.linalg.vector_norm(cmd[:, :2], dim=-1) < lin_threshold) & (cmd[:, 2].abs() < ang_threshold)
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    if not hasattr(env, "_stand_foot_sensor_ids"):
        body_names = ("Tibia_1", "Tibia_2", "Tibia_3", "Tibia_4")
        sensor_names = sensor.body_names
        missing_sensor = [name for name in body_names if name not in sensor_names]
        if missing_sensor:
            raise ValueError(f"Missing foot bodies for stand-still contact reward: {missing_sensor}.")
        env._stand_foot_sensor_ids = [sensor_names.index(name) for name in body_names]
    forces = sensor.data.net_forces_w[:, env._stand_foot_sensor_ids]
    in_contact = (torch.linalg.vector_norm(forces, dim=-1) > contact_threshold).to(forces.dtype)
    missing_contacts = 4.0 - in_contact.sum(dim=-1)
    return missing_contacts * is_standing.to(forces.dtype)


def stand_still_joint_vel_l2(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    lin_threshold: float = 0.05,
    ang_threshold: float = 0.05,
) -> torch.Tensor:
    """Penalize joint motion when the robot is commanded to stand still."""
    cmd = env.command_manager.get_command(command_name)
    is_standing = (torch.linalg.vector_norm(cmd[:, :2], dim=-1) < lin_threshold) & (cmd[:, 2].abs() < ang_threshold)
    asset: Articulation = env.scene[asset_cfg.name]
    joint_vel_sq = torch.sum(torch.square(asset.data.joint_vel[:, asset_cfg.joint_ids]), dim=-1)
    return joint_vel_sq * is_standing.to(joint_vel_sq.dtype)


def joint_power_l1(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize mechanical power draw across all joints."""
    asset: Articulation = env.scene[asset_cfg.name]
    power = torch.abs(asset.data.applied_torque[:, asset_cfg.joint_ids] * asset.data.joint_vel[:, asset_cfg.joint_ids])
    return torch.sum(power, dim=-1)
