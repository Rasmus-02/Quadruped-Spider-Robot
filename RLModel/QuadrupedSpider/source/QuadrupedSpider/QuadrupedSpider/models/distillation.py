import torch
import torch.nn as nn
import torch.nn.functional as F
from rsl_rl.algorithms import Distillation
from rsl_rl.runners import OnPolicyRunner


class DistillationRolloutBuffer:
    """Rollout buffer storing student inputs, teacher actions, and reconstruction targets[cite: 47]."""

    def __init__(self, num_envs: int, num_steps: int, obs_example, num_actions: int, device: str = "cpu"):
        self.num_envs = num_envs
        self.num_steps = num_steps
        self.device = device
        self.step = 0
        self.initial_hidden = None

        keep_groups = (
            "proprioception",
            "teacher_proprioception",
            "exteroception",
            "exteroception_validity",
            "scan_noise_mode",
            "teacher_exteroception",
            "privileged",
        )
        self.observations = {
            group: torch.zeros(
                (num_steps, num_envs, *obs_example[group].shape[1:]),
                dtype=torch.float32,
                device=device,
            )
            for group in keep_groups
            if group in obs_example
        }
        self.teacher_actions = torch.zeros(
            (num_steps, num_envs, num_actions), dtype=torch.float32, device=device
        )
        self.dones = torch.zeros((num_steps, num_envs), dtype=torch.bool, device=device)

    def set_initial_hidden(self, hidden):
        if hidden is None:
            self.initial_hidden = None
            return
        with torch.inference_mode(False):
            self.initial_hidden = hidden.detach().clone().to(self.device)

    def add(self, obs, teacher_actions, dones):
        for group in self.observations:
            self.observations[group][self.step].copy_(obs[group])
        self.teacher_actions[self.step].copy_(teacher_actions)
        self.dones[self.step].copy_(dones.bool())
        self.step += 1

    def clear(self):
        self.step = 0
        self.initial_hidden = None


class NativeBeliefDistillation(Distillation):
    """Dual-loss belief state distillation algorithm[cite: 36, 41, 47]."""

    def __init__(
        self,
        student_policy,
        teacher_policy,
        lambda_bc=1.0,
        lambda_rec=0.5,
        lambda_latent=0.1,
        sequence_length=10,
        **kwargs,
    ):
        super().__init__(student_policy, **kwargs)
        self.student = self.policy
        self.teacher = teacher_policy

        self.rnd = False
        self.empirical_normalization = False

        self.teacher.eval()
        self.teacher.requires_grad_(False)

        if hasattr(self.student, "load_from_teacher"):
            self.student.load_from_teacher(self.teacher)
        self.optimizer = torch.optim.Adam(
            [parameter for parameter in self.student.parameters() if parameter.requires_grad],
            lr=self.learning_rate,
        )

        self.lambda_bc = lambda_bc
        self.lambda_rec = lambda_rec
        self.lambda_latent = lambda_latent
        self.sequence_length = max(1, int(sequence_length))
        self.custom_storage = None
        self.last_obs = None
        self.last_teacher_actions = None

    def init_storage(self, num_envs, num_steps, obs, num_actions=12):
        self.custom_storage = DistillationRolloutBuffer(
            num_envs=num_envs,
            num_steps=num_steps,
            obs_example=obs,
            num_actions=num_actions,
            device=self.device,
        )

    def _build_teacher_obs(self, obs):
        return {
            "proprioception": obs.get("teacher_proprioception", obs["proprioception"]),
            "exteroception": obs.get("teacher_exteroception", obs["exteroception"]),
            "privileged": obs["privileged"],
        }

    def act(self, obs):
        self.last_obs = obs
        if self.custom_storage is not None and self.custom_storage.step == 0:
            self.custom_storage.set_initial_hidden(self.student.get_hidden_states())

        actions = self.student.act(obs)
        self.transition.actions = actions.detach()

        with torch.no_grad():
            teacher_obs = self._build_teacher_obs(obs)
            teacher_actions = self.teacher.act_inference(teacher_obs)

        self.last_teacher_actions = teacher_actions.detach()
        self.transition.privileged_actions = self.last_teacher_actions
        return self.transition.actions

    def process_env_step(self, obs, rewards, dones, extras):
        if self.custom_storage is not None and self.last_obs is not None:
            self.custom_storage.add(self.last_obs, self.last_teacher_actions, dones)

        if hasattr(self.student, "reset"):
            self.student.reset(dones)

    def compute_returns(self, last_critic_obs):
        pass

    def update(self):
        storage = self.custom_storage
        if storage is None:
            raise RuntimeError("Rollout storage has not been initialized.")

        totals = {
            "behavior": 0.0,
            "belief_map": 0.0,
            "privileged": 0.0,
            "latent": 0.0,
            "base_lin_vel_sq_error": 0.0,
            "friction_sq_error": 0.0,
            "alpha_nominal_sum": 0.0,
            "alpha_offset_sum": 0.0,
            "alpha_noisy_sum": 0.0,
            "alpha_blackout_sum": 0.0,
        }
        metric_counts = {
            "updates": 0,
            "base_lin_vel": 0,
            "friction": 0,
            "alpha_nominal": 0,
            "alpha_offset": 0,
            "alpha_noisy": 0,
            "alpha_blackout": 0,
        }

        proprio_all = storage.observations["proprioception"][: storage.step].clone()
        teacher_proprio_all = storage.observations.get("teacher_proprioception")
        if teacher_proprio_all is None:
            teacher_proprio_all = proprio_all
        else:
            teacher_proprio_all = teacher_proprio_all[: storage.step].clone()
        extero_all = storage.observations["exteroception"][: storage.step].clone()
        validity_all = storage.observations.get("exteroception_validity")
        if validity_all is None:
            validity_all = torch.ones_like(extero_all)
        else:
            validity_all = validity_all[: storage.step].clone()
        noise_mode_all = storage.observations.get("scan_noise_mode")
        if noise_mode_all is None:
            noise_mode_all = torch.zeros((storage.step, storage.num_envs, 1), device=storage.device)
        else:
            noise_mode_all = noise_mode_all[: storage.step].clone()
        target_extero_key = "teacher_exteroception" if "teacher_exteroception" in storage.observations else "exteroception"
        target_extero_all = storage.observations[target_extero_key][: storage.step].clone()
        target_priv_all = storage.observations["privileged"][: storage.step].clone()
        teacher_act_all = storage.teacher_actions[: storage.step].clone()
        dones_all = storage.dones[: storage.step].clone()

        for _ in range(self.num_learning_epochs):
            if hasattr(self.student, "reset"):
                self.student.reset(hidden_states=storage.initial_hidden)

            for seq_start in range(0, storage.step, self.sequence_length):
                seq_end = min(seq_start + self.sequence_length, storage.step)

                validity_seq = validity_all[seq_start:seq_end] > 0.5
                target_seq = target_extero_all[seq_start:seq_end]
                target_priv_seq = target_priv_all[seq_start:seq_end]

                student_actions, est_extero, est_priv, belief_state, alpha = self.student.forward_sequence(
                    proprio_all[seq_start:seq_end],
                    extero_all[seq_start:seq_end],
                    dones_all[seq_start:seq_end],
                    validity_seq=validity_seq,
                )

                # Extra weight applies only to actual missing rays, not ordinary scan noise.
                cell_weights = torch.where(~validity_seq, 5.0, 1.0)
                sq_err = (est_extero - target_seq).square()
                map_rec_loss = (sq_err * cell_weights).mean()

                behavior_loss = F.mse_loss(student_actions, teacher_act_all[seq_start:seq_end])
                with torch.no_grad():
                    target_priv_normalized = self.teacher.priv_normalizer(target_priv_seq)
                    teacher_obs = {
                        "proprioception": teacher_proprio_all[seq_start:seq_end],
                        "exteroception": target_seq,
                        "privileged": target_priv_seq,
                    }
                    _, teacher_latent = self.teacher.encode_actor_inputs(teacher_obs)
                priv_rec_loss = F.mse_loss(est_priv, target_priv_normalized)
                latent_loss = F.mse_loss(belief_state, teacher_latent)
                rec_loss = map_rec_loss + 0.25 * priv_rec_loss

                loss = (
                    self.lambda_bc * behavior_loss
                    + self.lambda_rec * rec_loss
                    + self.lambda_latent * latent_loss
                )

                self.optimizer.zero_grad()
                loss.backward()
                if self.max_grad_norm > 0:
                    nn.utils.clip_grad_norm_(self.student.parameters(), self.max_grad_norm)
                self.optimizer.step()

                if hasattr(self.student, "detach_hidden_states"):
                    self.student.detach_hidden_states()

                totals["behavior"] += behavior_loss.item()
                totals["belief_map"] += map_rec_loss.item()
                totals["privileged"] += priv_rec_loss.item()
                totals["latent"] += latent_loss.item()
                metric_counts["updates"] += 1

                with torch.no_grad():
                    if self.teacher.actor_obs_normalization:
                        predicted_priv = self.teacher.priv_normalizer.inverse(est_priv.detach())
                    else:
                        predicted_priv = est_priv.detach()
                    priv_error = predicted_priv - target_priv_seq
                    base_lin_vel_error = priv_error[..., :3]
                    totals["base_lin_vel_sq_error"] += base_lin_vel_error.square().sum().item()
                    metric_counts["base_lin_vel"] += base_lin_vel_error.numel()

                    # The 39-D privileged layout places four foot-friction values at indices 24-27.
                    friction_error = priv_error[..., 24:28]
                    totals["friction_sq_error"] += friction_error.square().sum().item()
                    metric_counts["friction"] += friction_error.numel()

                    blackout_steps = ~validity_seq.any(dim=-1)
                    noise_modes = noise_mode_all[seq_start:seq_end].squeeze(-1)
                    alpha_per_step = alpha.mean(dim=-1)
                    for mode, label in ((0, "nominal"), (1, "offset"), (2, "noisy")):
                        mode_steps = (noise_modes == mode) & ~blackout_steps
                        if mode_steps.any():
                            totals[f"alpha_{label}_sum"] += alpha_per_step[mode_steps].sum().item()
                            metric_counts[f"alpha_{label}"] += int(mode_steps.sum().item())
                    if blackout_steps.any():
                        totals["alpha_blackout_sum"] += alpha_per_step[blackout_steps].sum().item()
                        metric_counts["alpha_blackout"] += int(blackout_steps.sum().item())

        storage.clear()

        update_count = max(1, metric_counts["updates"])
        mean_behavior = totals["behavior"] / update_count
        mean_belief_map = totals["belief_map"] / update_count
        mean_privileged = totals["privileged"] / update_count
        mean_latent = totals["latent"] / update_count

        return {
            "surrogate": mean_behavior,
            "value_loss": mean_belief_map,
            "behavior_loss": mean_behavior,
            "map_rec_loss": mean_belief_map,
            "belief_map_loss": mean_belief_map,
            "priv_rec_loss": mean_privileged,
            "latent_loss": mean_latent,
            "base_lin_vel_rmse": (
                totals["base_lin_vel_sq_error"] / max(1, metric_counts["base_lin_vel"])
            )
            ** 0.5,
            "friction_rmse": (
                totals["friction_sq_error"] / max(1, metric_counts["friction"])
            )
            ** 0.5,
            "encoder_gate_alpha_nominal": (
                totals["alpha_nominal_sum"] / max(1, metric_counts["alpha_nominal"])
            ),
            "encoder_gate_alpha_offset": (
                totals["alpha_offset_sum"] / max(1, metric_counts["alpha_offset"])
            ),
            "encoder_gate_alpha_noisy": (
                totals["alpha_noisy_sum"] / max(1, metric_counts["alpha_noisy"])
            ),
            "encoder_gate_alpha_blackout": (
                totals["alpha_blackout_sum"] / max(1, metric_counts["alpha_blackout"])
            ),
            "reconstruction_loss": mean_belief_map + 0.25 * mean_privileged,
        }


class NativeDistillationRunner(OnPolicyRunner):
    """Custom runner that accepts a pre-loaded TeacherActorCritic and trains StudentActorCritic[cite: 47]."""

    def __init__(self, env, train_cfg, teacher_policy, log_dir=None, device="cpu"):
        self.teacher_policy = teacher_policy
        super().__init__(env, train_cfg, log_dir, device)

    def _construct_algorithm(self, obs):
        from .belief_actor import StudentActorCritic

        student_cfg = self.policy_cfg.copy()
        student_cfg.pop("class_name", None)
        self.student = StudentActorCritic(
            num_actions=self.env.num_actions,
            obs=obs,
            **student_cfg,
        ).to(self.device)

        alg_cfg = self.alg_cfg.copy()
        alg_cfg.pop("class_name", None)
        alg = NativeBeliefDistillation(
            student_policy=self.student,
            teacher_policy=self.teacher_policy,
            device=self.device,
            **alg_cfg,
        )

        alg.init_storage(
            num_envs=self.env.num_envs,
            num_steps=self.num_steps_per_env,
            obs=obs,
            num_actions=self.env.num_actions,
        )
        return alg