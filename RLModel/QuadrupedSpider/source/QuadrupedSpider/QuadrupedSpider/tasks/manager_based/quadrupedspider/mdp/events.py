import torch

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg

FOOT_BODY_NAMES = ("Tibia_1", "Tibia_2", "Tibia_3", "Tibia_4")


def _ensure_randomization_state(env) -> None:
    if not hasattr(env, "_foot_friction"):
        env._foot_friction = torch.zeros((env.num_envs, 4), device=env.device)
    if not hasattr(env, "_base_mass_offset"):
        env._base_mass_offset = torch.zeros((env.num_envs, 1), device=env.device)
    if not hasattr(env, "_external_wrench_b"):
        env._external_wrench_b = torch.zeros((env.num_envs, 6), device=env.device)
    if not hasattr(env, "_external_wrench_active"):
        env._external_wrench_active = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


def _resolve_env_ids(env, env_ids: torch.Tensor | slice | None) -> torch.Tensor:
    if env_ids is None:
        return torch.arange(env.num_envs, device=env.device)
    if isinstance(env_ids, slice):
        return torch.arange(env.num_envs, device=env.device)[env_ids]
    return env_ids.to(device=env.device, dtype=torch.long)


def randomize_robot_materials(
    env,
    env_ids: torch.Tensor | None,
    static_friction_range: tuple[float, float],
    dynamic_friction_range: tuple[float, float],
    restitution_range: tuple[float, float],
    asset_cfg: SceneEntityCfg,
) -> None:
    """Randomize material properties per body and cache each foot's static friction."""
    _ensure_randomization_state(env)
    asset: Articulation = env.scene[asset_cfg.name]
    ids = _resolve_env_ids(env, env_ids)
    ids_cpu = ids.cpu()
    body_names = asset.data.body_names
    missing = [name for name in FOOT_BODY_NAMES if name not in body_names]
    if missing:
        raise ValueError(f"Missing foot bodies for material randomization: {missing}")

    shape_counts = [
        asset._physics_sim_view.create_rigid_body_view(link_path).max_shapes
        for link_path in asset.root_physx_view.link_paths[0]
    ]
    if len(shape_counts) != asset.num_bodies or sum(shape_counts) != asset.root_physx_view.max_shapes:
        raise ValueError("Could not map articulation material shapes to rigid bodies.")

    num_envs = len(ids)
    num_bodies = asset.num_bodies
    static_friction = torch.empty((num_envs, num_bodies), device="cpu").uniform_(*static_friction_range)
    dynamic_friction = torch.empty((num_envs, num_bodies), device="cpu").uniform_(*dynamic_friction_range)
    dynamic_friction = torch.minimum(dynamic_friction, static_friction)
    restitution = torch.empty((num_envs, num_bodies), device="cpu").uniform_(*restitution_range)

    materials = asset.root_physx_view.get_material_properties()
    start = 0
    for body_id, shape_count in enumerate(shape_counts):
        end = start + shape_count
        if shape_count:
            materials[ids_cpu, start:end, 0] = static_friction[:, body_id, None]
            materials[ids_cpu, start:end, 1] = dynamic_friction[:, body_id, None]
            materials[ids_cpu, start:end, 2] = restitution[:, body_id, None]
        start = end
    asset.root_physx_view.set_material_properties(materials, ids_cpu)

    foot_ids = [body_names.index(name) for name in FOOT_BODY_NAMES]
    env._foot_friction[ids] = static_friction[:, foot_ids].to(env.device)


def randomize_base_mass(
    env,
    env_ids: torch.Tensor | None,
    mass_distribution_params: tuple[float, float],
    asset_cfg: SceneEntityCfg,
) -> None:
    """Apply and cache an additive payload mass offset on the base link."""
    _ensure_randomization_state(env)
    asset: Articulation = env.scene[asset_cfg.name]
    ids = _resolve_env_ids(env, env_ids)
    ids_cpu = ids.cpu()
    body_names = asset.data.body_names
    if "base_link" not in body_names:
        raise ValueError(f"Missing base_link for mass randomization. Available: {body_names}")
    base_id = body_names.index("base_link")

    offset = torch.empty((len(ids), 1), device="cpu").uniform_(*mass_distribution_params)
    default_mass = asset.data.default_mass.cpu()[ids_cpu, base_id]
    offset[:, 0] = torch.maximum(offset[:, 0], 1e-6 - default_mass)
    randomized_mass = default_mass + offset[:, 0]

    masses = asset.root_physx_view.get_masses()
    masses[ids_cpu, base_id] = randomized_mass
    asset.root_physx_view.set_masses(masses, ids_cpu)

    inertias = asset.root_physx_view.get_inertias()
    default_inertia = asset.data.default_inertia.cpu()[ids_cpu, base_id]
    scale = randomized_mass / default_mass
    inertias[ids_cpu, base_id] = default_inertia * scale[:, None]
    asset.root_physx_view.set_inertias(inertias, ids_cpu)
    env._base_mass_offset[ids, 0] = offset[:, 0].to(env.device)


def toggle_base_external_wrench(
    env,
    env_ids: torch.Tensor | None,
    force_range: tuple[float, float],
    torque_range: tuple[float, float],
    asset_cfg: SceneEntityCfg,
) -> None:
    """Toggle a short-lived base-link wrench and cache it in the base frame."""
    _ensure_randomization_state(env)
    asset: Articulation = env.scene[asset_cfg.name]
    ids = _resolve_env_ids(env, env_ids)
    body_ids = asset_cfg.body_ids
    if isinstance(body_ids, slice):
        body_ids = [asset.data.body_names.index("base_link")]
    elif isinstance(body_ids, int):
        body_ids = [body_ids]
    else:
        body_ids = list(body_ids)
    if len(body_ids) != 1:
        raise ValueError("External wrench event must target exactly one body (base_link).")

    active = ~env._external_wrench_active[ids]
    forces = torch.zeros((len(ids), 1, 3), device=asset.device)
    torques = torch.zeros_like(forces)
    active_count = int(active.sum().item())
    if active_count:
        forces[active, 0] = torch.empty((active_count, 3), device=asset.device).uniform_(*force_range)
        torques[active, 0] = torch.empty((active_count, 3), device=asset.device).uniform_(*torque_range)

    asset.permanent_wrench_composer.set_forces_and_torques(
        forces=forces,
        torques=torques,
        body_ids=body_ids,
        env_ids=ids,
    )
    env._external_wrench_b[ids] = torch.cat((forces[:, 0], torques[:, 0]), dim=-1)
    env._external_wrench_active[ids] = active


def clear_base_external_wrench(
    env,
    env_ids: torch.Tensor | slice | None,
    asset_cfg: SceneEntityCfg,
) -> None:
    """Clear active base-link wrenches when environments reset."""
    _ensure_randomization_state(env)
    asset: Articulation = env.scene[asset_cfg.name]
    ids = _resolve_env_ids(env, env_ids)
    body_ids = asset_cfg.body_ids
    if isinstance(body_ids, slice):
        body_ids = [asset.data.body_names.index("base_link")]
    elif isinstance(body_ids, int):
        body_ids = [body_ids]
    else:
        body_ids = list(body_ids)

    zeros = torch.zeros((len(ids), len(body_ids), 3), device=asset.device)
    asset.permanent_wrench_composer.set_forces_and_torques(
        forces=zeros,
        torques=zeros.clone(),
        body_ids=body_ids,
        env_ids=ids,
    )
    env._external_wrench_b[ids] = 0.0
    env._external_wrench_active[ids] = False
