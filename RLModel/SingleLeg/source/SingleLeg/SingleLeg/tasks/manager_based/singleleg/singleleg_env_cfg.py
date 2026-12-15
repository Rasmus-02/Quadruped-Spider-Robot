import math
import isaaclab.sim as sim_utils
from isaaclab.actuators import DelayedPDActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg, mdp
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise


# =====================================================================================
# Robot definition (SingleLeg.usd - static base, Leg 3 active at +45, +20, -20 deg)
# =====================================================================================

SINGLE_LEG_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path="/home/rasmus/Robotics/MastersThesis/RLModel/SingleLeg.usd",
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            rigid_body_enabled=True,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=10.0,
            enable_gyroscopic_forces=True,
        ),
        activate_contact_sensors=False,
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            fix_root_link=True,
            solver_position_iteration_count=4,
            solver_velocity_iteration_count=2,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.35),
        rot=(1.0, 0.0, 0.0, 0.0),
        joint_pos={
            "Chassis_Hip3": 0.7854,
            "Yaw3_Femur3": 0.3491,
            "Femur3_Tibia3": -0.3491,
        },
    ),
    actuators={
        "active_leg": DelayedPDActuatorCfg(
            joint_names_expr=["Chassis_Hip3", "Yaw3_Femur3", "Femur3_Tibia3"],
            effort_limit_sim=14.0,
            velocity_limit_sim=2.5,
            stiffness=25.0,
            damping=0.8,
            armature=0.008,
            min_delay=1,
            max_delay=3,
        ),
    },
)


# =====================================================================================
# Scene definition
# =====================================================================================


@configclass
class SinglelegSceneCfg(InteractiveSceneCfg):
    """Configuration for a static single-leg test bench scene."""

    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(size=(100.0, 100.0)),
    )

    robot: ArticulationCfg = SINGLE_LEG_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    dome_light = AssetBaseCfg(
        prim_path="/World/DomeLight",
        spawn=sim_utils.DomeLightCfg(color=(0.9, 0.9, 0.9), intensity=500.0),
    )


# =====================================================================================
# MDP settings
# =====================================================================================

ACTIVE_JOINTS = ["Chassis_Hip3", "Yaw3_Femur3", "Femur3_Tibia3"]


@configclass
class ActionsCfg:
    """Action specifications for the MDP."""

    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=ACTIVE_JOINTS,
        scale=0.25,
        use_default_offset=True,
    )


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group with realistic encoder noise."""

        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel,
            noise=Unoise(n_min=-0.01, n_max=0.01),
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=ACTIVE_JOINTS)},
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel,
            scale=0.05,
            noise=Unoise(n_min=-0.05, n_max=0.05),
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=ACTIVE_JOINTS)},
        )
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self) -> None:
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    """Configuration for domain randomization and disturbance events."""

    # Randomize limb masses (+-30%) at startup
    randomize_limb_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["Femur_3", "Tibia_3"]),
            "mass_distribution_params": (0.7, 1.3),
            "operation": "scale",
            "recompute_inertia": True,
        },
    )

    # Randomize CoM offset (+-1.5 cm) to account for cables, print tolerances, etc.
    randomize_limb_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["Femur_3", "Tibia_3"]),
            "com_range": {"x": (-0.015, 0.015), "y": (-0.015, 0.015), "z": (-0.015, 0.015)},
        },
    )

    # Randomize PD stiffness and damping slightly around nominal (15.0 / 1.8)
    randomize_actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=ACTIVE_JOINTS),
            "stiffness_distribution_params": (0.85, 1.15),
            "damping_distribution_params": (0.85, 1.15),
            "operation": "scale",
        },
    )

    # Start each episode displaced within safe mechanical limits
    reset_leg_joints = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=ACTIVE_JOINTS),
            "position_range": (-0.35, 0.35),
            "velocity_range": (-0.5, 0.5),
        },
    )

    # Push both femur and tibia (torque on tibia mimics pushing at the foot tip)
    push_leg = EventTerm(
        func=mdp.apply_external_force_torque,
        mode="interval",
        interval_range_s=(1.0, 2.5),
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["Femur_3", "Tibia_3"]),
            "force_range": (-10.0, 10.0),
            "torque_range": (-2.5, 2.5),
        },
    )


@configclass
class RewardsCfg:
    """Reward terms for the MDP."""

    # Track default upright pose (+45, +20, -20 deg)
    pose_tracking = RewTerm(
        func=mdp.joint_deviation_l1,
        weight=-5.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=ACTIVE_JOINTS)},
    )

    # Penalize high torque spikes
    joint_torques = RewTerm(
        func=mdp.joint_torques_l2,
        weight=-1.0e-4,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=ACTIVE_JOINTS)},
    )

    # Dampen velocity so the leg glides smoothly instead of snapping
    joint_vel_l2 = RewTerm(
        func=mdp.joint_vel_l2,
        weight=-0.5,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=ACTIVE_JOINTS)},
    )

    # Smoothness regularization for real hardware
    action_rate = RewTerm(
        func=mdp.action_rate_l2,
        weight=-0.15,
    )

    action_l2 = RewTerm(
        func=mdp.action_l2,
        weight=-0.01,
    )

    dof_acc_l2 = RewTerm(
        func=mdp.joint_acc_l2,
        weight=-2.5e-7,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=ACTIVE_JOINTS)},
    )


@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)


# =====================================================================================
# Environment configuration
# =====================================================================================


@configclass
class SinglelegEnvCfg(ManagerBasedRLEnvCfg):
    scene: SinglelegSceneCfg = SinglelegSceneCfg(num_envs=4096, env_spacing=2.0)

    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self) -> None:
        """Post initialization."""
        # 200 Hz PhysX / 50 Hz policy
        self.decimation = 4
        self.episode_length_s = 8.0

        self.viewer.eye = (1.2, 1.2, 0.8)
        self.viewer.lookat = (0.0, 0.0, 0.35)

        self.sim.dt = 1 / 200
        self.sim.render_interval = self.decimation
        self.sim.physx.enable_external_forces_every_iteration = True