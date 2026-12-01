from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise
import isaaclab.envs.mdp as mdp

from .quadrupedspider_base_env_cfg import QuadrupedspiderEnvCfg
from . import mdp as custom_mdp


@configclass
class StudentObservationsCfg:
    @configclass
    class ProprioceptionCfg(ObsGroup):
        """Proprioceptive inputs (57 dims)."""
        base_ang_vel = ObsTerm(
            func=mdp.base_ang_vel, scale=0.25, noise=Unoise(n_min=-0.2, n_max=0.2), clip=(-100.0, 100.0)
        )
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05), clip=(-100.0, 100.0)
        )
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01), clip=(-100.0, 100.0)
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel, scale=0.05, noise=Unoise(n_min=-1.5, n_max=1.5), clip=(-100.0, 100.0)
        )
        joint_effort = ObsTerm(
            func=mdp.joint_effort, scale=0.05, noise=Unoise(n_min=-0.5, n_max=0.5), clip=(-100.0, 100.0)
        )
        actions = ObsTerm(func=mdp.last_action, clip=(-100.0, 100.0))

        def __post_init__(self) -> None:
            self.enable_corruption = True
            self.concatenate_terms = True
            self.history_length = 0

    @configclass
    class TeacherProprioceptionCfg(ObsGroup):
        """Noise-free proprioception matching the Teacher's training inputs."""
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, scale=0.25, clip=(-100.0, 100.0))
        projected_gravity = ObsTerm(func=mdp.projected_gravity, clip=(-100.0, 100.0))
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, clip=(-100.0, 100.0))
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, scale=0.05, clip=(-100.0, 100.0))
        joint_effort = ObsTerm(func=mdp.joint_effort, scale=0.05, clip=(-100.0, 100.0))
        actions = ObsTerm(func=mdp.last_action, clip=(-100.0, 100.0))

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True
            self.history_length = 0

    @configclass
    class ExteroceptionCfg(ObsGroup):
        """corrupted 4x52 foot-centered height scan (208 dims)."""
        noisy_height_grid = ObsTerm(
            func=custom_mdp.corrupted_height_scan,
            params={
                "sensor_cfg": SceneEntityCfg("height_scanner"),
                "robot_cfg": SceneEntityCfg("robot"),
                "noise_std": 0.005,
                "dropout_prob": 0.03,
                "blackout_prob": 0.005,
                "blackout_duration_steps": (25, 100),
                "outlier_prob": 0.03,
            },
            clip=(-1.0, 1.0),
        )

        def __post_init__(self) -> None:
            self.enable_corruption = True
            self.concatenate_terms = True
            self.history_length = 0

    @configclass
    class ExteroceptionValidityCfg(ObsGroup):
        """Binary per-ray validity used by the student and its reconstruction loss."""
        validity = ObsTerm(func=custom_mdp.student_scan_validity)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True
            self.history_length = 0

    @configclass
    class ScanNoiseModeCfg(ObsGroup):
        """Episode noise mode for training diagnostics; not consumed by the student policy."""
        mode = ObsTerm(func=custom_mdp.student_scan_noise_mode)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True
            self.history_length = 0

    @configclass
    class TeacherExteroceptionCfg(ObsGroup):
        """Noiseless 4x52 foot height scan (208 dims) used as Teacher input and target."""
        true_foot_scan = ObsTerm(
            func=custom_mdp.foot_height_scan,
            params={
                "sensor_cfg": SceneEntityCfg("height_scanner"),
                "robot_cfg": SceneEntityCfg("robot"),
            },
            clip=(-1.0, 1.0),
        )

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True
            self.history_length = 0

    @configclass
    class PrivilegedCfg(ObsGroup):
        """Privileged physical state shared by teacher and student."""
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, clip=(-100.0, 100.0))
        foot_contact_states = ObsTerm(
            func=custom_mdp.foot_contact_states,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="Tibia_[1-4]")},
        )
        foot_contact_forces = ObsTerm(
            func=custom_mdp.foot_contact_forces,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="Tibia_[1-4]"), "scale": 0.02},
        )
        undesired_contact_states = ObsTerm(
            func=custom_mdp.undesired_contact_states,
            params={
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["base_link", "Femur_[1-4]"]),
            },
        )
        foot_friction = ObsTerm(func=custom_mdp.foot_friction)
        base_mass_offset = ObsTerm(func=custom_mdp.base_mass_offset)
        external_wrench = ObsTerm(func=custom_mdp.external_wrench)
        foot_air_time = ObsTerm(
            func=custom_mdp.foot_air_time,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="Tibia_[1-4]")},
        )

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True
            self.history_length = 0

    proprioception: ProprioceptionCfg = ProprioceptionCfg()
    teacher_proprioception: TeacherProprioceptionCfg = TeacherProprioceptionCfg()
    exteroception: ExteroceptionCfg = ExteroceptionCfg()
    exteroception_validity: ExteroceptionValidityCfg = ExteroceptionValidityCfg()
    scan_noise_mode: ScanNoiseModeCfg = ScanNoiseModeCfg()
    teacher_exteroception: TeacherExteroceptionCfg = TeacherExteroceptionCfg()
    privileged: PrivilegedCfg = PrivilegedCfg()

@configclass
class QuadrupedSpiderStudentEnvCfg(QuadrupedspiderEnvCfg):
    observations: StudentObservationsCfg = StudentObservationsCfg()