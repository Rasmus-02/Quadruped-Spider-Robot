from __future__ import annotations

from typing import Sequence

import torch
from isaaclab.envs.mdp import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.utils import configclass


class OmniVelocityCommand(UniformVelocityCommand):
    """Uniform velocity command with a dedicated fraction of pure turn-in-place environments."""

    cfg: OmniVelocityCommandCfg

    def _resample_command(self, env_ids: Sequence[int]):
        super()._resample_command(env_ids)
        r = torch.empty(len(env_ids), device=self.device).uniform_(0.0, 1.0)
        turn_mask = (r < self.cfg.rel_turn_in_place_envs) & ~self.is_standing_env[env_ids]
        turn_ang_vel = torch.empty(len(env_ids), device=self.device).uniform_(*self.cfg.ranges.ang_vel_z)

        self.vel_command_b[env_ids, 0] = torch.where(turn_mask, 0.0, self.vel_command_b[env_ids, 0])
        self.vel_command_b[env_ids, 1] = torch.where(turn_mask, 0.0, self.vel_command_b[env_ids, 1])
        self.vel_command_b[env_ids, 2] = torch.where(turn_mask, turn_ang_vel, self.vel_command_b[env_ids, 2])
        self.is_heading_env[env_ids] = torch.where(turn_mask, False, self.is_heading_env[env_ids])


@configclass
class OmniVelocityCommandCfg(UniformVelocityCommandCfg):
    class_type: type = OmniVelocityCommand
    rel_turn_in_place_envs: float = 0.15
