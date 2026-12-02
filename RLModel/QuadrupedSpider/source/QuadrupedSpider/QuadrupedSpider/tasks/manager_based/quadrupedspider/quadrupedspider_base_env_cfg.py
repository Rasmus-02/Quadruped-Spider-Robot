# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import math

from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.terrains.config.rough import ROUGH_TERRAINS_CFG
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.envs import ManagerBasedRLEnvCfg, mdp
from isaaclab.envs.mdp import UniformVelocityCommandCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass

from . import mdp as custom_mdp

# =====================================================================================
# Robot definition
# =====================================================================================

QUADRUPED_SPIDER_BASE_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path="/home/rasmus/Robotics/MastersThesis/RLModel/QuadrupedSpiderV2-22.5-28.usd",
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            rigid_body_enabled=True,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=10.0,
            enable_gyroscopic_forces=True,
        ),
        activate_contact_sensors=True,
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=4,
            solver_velocity_iteration_count=2,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.35),
        rot=(1.0, 0.0, 0.0, 0.0),
        joint_pos={
            # Diagonal yaw setup (+-45 degrees)
            "Chassis_Hip1": -0.7854,
            "Chassis_Hip4": -0.7854,
            "Chassis_Hip2": 0.7854,
            "Chassis_Hip3": 0.7854,
            # Femur +30 deg, Tibia -30 deg
            ".*_Femur[1-4]$": 0.5236,
            ".*_Tibia[1-4]$": -0.5236,
        },
    ),
    actuators={
        "legs": ImplicitActuatorCfg(
            joint_names_expr=[".*"],
            effort_limit_sim=14.0,
            velocity_limit_sim=33.0,
            stiffness=25.0,
            damping=1.5,
            armature=0.008,
        ),
    },
)


# =====================================================================================
# Scene definition
# =====================================================================================


@configclass
class QuadrupedspiderSceneCfg(InteractiveSceneCfg):
    """Configuration for the quadruped spider robot scene."""

    # Procedural Rough Terrain (replaces GroundPlaneCfg)
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",
        terrain_generator=ROUGH_TERRAINS_CFG,
        max_init_terrain_level=0,
        collision_group=-1,
    )

    # Robot articulation
    robot: ArticulationCfg = QUADRUPED_SPIDER_BASE_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    # LiDAR RayCaster sensor to scan the ground (17x17 = 289 rays)
    height_scanner = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base_link",
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(size=(2.8, 2.8), resolution=0.10),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )

    contact_forces = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/.*",
        history_length=3,
        track_air_time=True,
    )

    tof_sensor = RayCasterCfg(
        prim_path="{ENV_REGEX_NS}/Robot/base_link",
        ray_alignment="world",
        pattern_cfg=patterns.GridPatternCfg(size=(0.0, 0.0), resolution=1.0),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
    )

    # Ambient lighting
    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(color=(0.9, 0.9, 0.9), intensity=500.0),
    )


# =====================================================================================
# MDP settings
# =====================================================================================


@configclass
class ActionsCfg:
    """Action specifications for the MDP."""

    joint_pos = mdp.JointPositionActionCfg(
      asset_name="robot",
      joint_names=[".*"],
      scale=0.45,
      use_default_offset=True,
    )


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""

        # IMU observations
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.25)
        projected_gravity = ObsTerm(func=mdp.projected_gravity)

        # Target command from command manager
        velocity_commands = ObsTerm(
            func=mdp.generated_commands,
            params={"command_name": "base_velocity"},
        )

        # Joint relative positions and velocities
        joint_pos = ObsTerm(func=mdp.joint_pos_rel)
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05)

        # Action history for smooth transitions
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    """Configuration for events."""

    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.1, 0.1), "y": (-0.1, 0.1), "yaw": (-3.14, 3.14)},
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )

    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*"]),
            "position_range": (-0.05, 0.05),
            "velocity_range": (0.0, 0.0),
        },
    )

    # Randomize robot material properties (random foot friction)
    randomize_friction = EventTerm(
        func=custom_mdp.randomize_robot_materials,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "static_friction_range": (0.2, 1.2),
            "dynamic_friction_range": (0.2, 1.0),
            "restitution_range": (0.0, 0.1),
        },
    )
    # Add a randomized payload mass to base_link at startup and cache the offset.
    randomize_mass = EventTerm(
        func=custom_mdp.randomize_base_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "mass_distribution_params": (-1.0, 1.5),
        },
    )
    # Ensure disturbances do not carry over between episodes.
    clear_external_wrench_on_reset = EventTerm(
        func=custom_mdp.clear_base_external_wrench,
        mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot", body_names="base_link")},
    )
    # Toggle a randomized base_link force/torque disturbance at short intervals.
    randomize_external_wrench = EventTerm(
        func=custom_mdp.toggle_base_external_wrench,
        mode="interval",
        interval_range_s=(1.5, 3.0),
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            "force_range": (-8, 8),
            "torque_range": (-1.5, 1.5),
        },
    )

    reset_exteroception_noise = EventTerm(
        func=custom_mdp.reset_exteroception_noise,
        mode="reset",
    )


@configclass
class CommandsCfg:
    """Command specifications for the MDP."""

    base_velocity = custom_mdp.OmniVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.1,
        rel_turn_in_place_envs=0.15,
        rel_heading_envs=0.75,
        heading_command=True,
        heading_control_stiffness=1.0,
        debug_vis=False,
        ranges=UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-1.4, 1.4),
            lin_vel_y=(-1.4, 1.4),
            ang_vel_z=(-2.0, 2.0),
            heading=(-math.pi, math.pi),
        ),
    )


@configclass
class RewardsCfg:
    """Reward terms for the MDP."""

    # Survival status
    alive = RewTerm(func=mdp.is_alive, weight=0.2)
    terminating = RewTerm(func=mdp.is_terminated, weight=-3.0)

    # Velocity tracking
    target_lin_vel_xy = RewTerm(
        func=mdp.track_lin_vel_xy_exp,
        weight=3.5,
        params={"command_name": "base_velocity", "std": 0.4, "asset_cfg": SceneEntityCfg("robot")},
    )
    target_ang_vel_z = RewTerm(
        func=mdp.track_ang_vel_z_exp,
        weight=1.5,
        params={"command_name": "base_velocity", "std": 0.35, "asset_cfg": SceneEntityCfg("robot")},
    )

    ## Posture and stability
    # ========================================================

    # Suppress vertical launching and bouncing (When "running" it otherwise just jumps forward).
    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-0.75)

    # Maintain safe chassis clearance without penalizing lifting over obstacles.
    belly_clearance_band = RewTerm(
        func=custom_mdp.belly_clearance_band,
        weight=-4.0,
        params={
            "min_clearance": 0.20,
            "max_clearance": 0.35,
            "chassis_radius": 0.25,
            "asset_cfg": SceneEntityCfg("robot"),
            "sensor_cfg": SceneEntityCfg("height_scanner"),
        },
    )
    hip_yaw_deviation = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-0.2,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names="Chassis_Hip[1-4]")},
    )
    # Penalize feet slipping.
    feet_slide = RewTerm(
        func=custom_mdp.feet_slide,
        weight=-0.5,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names="Tibia_[1-4]"),
            "asset_cfg": SceneEntityCfg("robot", body_names="Tibia_[1-4]"),
        },
    )
    # Discourage chassis or femur collisions with the terrain.
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-3.0,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=["base_link", "Femur_1", "Femur_2", "Femur_3", "Femur_4"],
            ),
            "threshold": 1.0,
        },
    )
    # Large action commands
    action_l2 = RewTerm(
        func=mdp.action_l2,
        weight=-0.005,
    )
    # Penalize instantaneous torque to discourage impulsive jumping actions.
    dof_torques_l2 = RewTerm(
        func=mdp.joint_torques_l2,
        weight=-1.5e-4,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    # Penalize rapid joint acceleration for smoother motion.
    dof_acc_l2 = RewTerm(
        func=mdp.joint_acc_l2,
        weight=-2.5e-7,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    # Penalize sustained torque above a safety-buffered continuous rating.
    continuous_torque_limit = RewTerm(
        func=custom_mdp.joint_rms_effort_above_continuous_limit,
        weight=-0.05,
        params={
            "limit": 4.8,
            "tau_window_s": 2.0,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    # IMU Gyro penalty: Penalize roll and pitch rotation rates
    ang_vel_xy_l2 = RewTerm(
        func=mdp.ang_vel_xy_l2,
        weight=-0.02,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    flat_orientation = RewTerm(
        func=mdp.flat_orientation_l2,
        weight=-1.0,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    # Smoothness regularization (Prevents jittery movement)
    action_rate = RewTerm(
        func=mdp.action_rate_l2,
        weight=-0.012,
    )
    # Keep all four feet planted while the velocity command is near zero.
    stand_still_contacts = RewTerm(
        func=custom_mdp.stand_still_missing_contacts,
        weight=-0.8,
        params={
            "command_name": "base_velocity",
            "sensor_cfg": SceneEntityCfg("contact_forces"),
        },
    )
    # Suppress residual joint motion only when standing still.
    stand_still_joint_vel = RewTerm(
        func=custom_mdp.stand_still_joint_vel_l2,
        weight=-0.05,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    # Penalize mechanical power without directly restricting swing speed.
    joint_power = RewTerm(
        func=custom_mdp.joint_power_l1,
        weight=-3.0e-4,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )


@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    # Episode timeout
    time_out = DoneTerm(func=mdp.time_out, time_out=True)

    # Drop termination
    base_height = DoneTerm(
        func=custom_mdp.tof_distance_below_minimum,
        params={"minimum_distance": 0.15, "sensor_cfg": SceneEntityCfg("tof_sensor")},
    )

    # Roll/pitch threshold termination
    bad_orientation = DoneTerm(
        func=mdp.bad_orientation,
        params={"limit_angle": math.pi / 2, "asset_cfg": SceneEntityCfg("robot")},
    )


@configclass
class CurriculumCfg:
    """Terrain curriculum terms for the MDP."""

    terrain_levels = CurrTerm(func=custom_mdp.terrain_levels_vel)


# =====================================================================================
# Environment configuration
# =====================================================================================


@configclass
class QuadrupedspiderEnvCfg(ManagerBasedRLEnvCfg):
    # Scene settings
    scene: QuadrupedspiderSceneCfg = QuadrupedspiderSceneCfg(num_envs=4096, env_spacing=4.0)

    # Sub-manager settings
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    events: EventCfg = EventCfg()

    # MDP reward and termination settings
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self) -> None:
        """Post initialization."""
        # Timings
        self.decimation = 4
        self.episode_length_s = 10.0

        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator = self.scene.terrain.terrain_generator.replace(
                curriculum=getattr(self.curriculum, "terrain_levels", None) is not None
            )

        # Viewport camera
        self.viewer.eye = (2.5, 2.5, 1.8)
        self.viewer.lookat = (0.0, 0.0, 0.05)

        # Simulation physics stepping (200 Hz PhysX / 50 Hz policy)
        self.sim.dt = 1 / 200
        self.sim.render_interval = self.decimation
        self.sim.physx.enable_external_forces_every_iteration = True