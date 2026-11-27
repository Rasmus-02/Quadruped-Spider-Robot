# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import wrap_to_pi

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
        reset_mask = env.episode_length_buf == 0
        if torch.any(reset_mask):
            env._torque_sq_ema[reset_mask] = effort_sq[reset_mask]

        alpha = env.step_dt / (tau_window_s + env.step_dt)
        env._torque_sq_ema = (1.0 - alpha) * env._torque_sq_ema + alpha * effort_sq

    excess_sq = torch.clamp(env._torque_sq_ema - (limit ** 2), min=0.0)
    return torch.sum(excess_sq, dim=-1)
