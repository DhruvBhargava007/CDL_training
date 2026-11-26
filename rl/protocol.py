"""Abstract batched steering env used by the expert and coach trainers."""
from dataclasses import dataclass
from typing import Protocol

import torch


@dataclass
class Step:
    obs: torch.Tensor  # (B, obs_dim), AFTER auto-reset of finished envs
    reward: torch.Tensor  # (B,)
    terminated: torch.Tensor  # (B,) bool: true MDP end (failure or success), do not bootstrap
    truncated: torch.Tensor  # (B,) bool: training time limit only, bootstrap from final_obs
    final_obs: torch.Tensor  # (B, obs_dim), BEFORE auto-reset (equals obs where not done)
    success: torch.Tensor  # (B,) bool: a checkpoint segment was passed in this step
    failure: torch.Tensor  # (B,) bool: the segment was failed in this step
    direction: torch.Tensor  # (B,) long, engaged direction for the NEXT action (matches obs): -1 reverse, +1 forward


class BatchedEnv(Protocol):
    num_envs: int
    obs_dim: int
    act_dim: int
    dt: float
    device: torch.device
    direction: torch.Tensor  # current engaged direction; policies must also be able to read it from obs

    def reset(self, mask: torch.Tensor | None = None) -> torch.Tensor:
        """Reset masked envs (all if None) and return the full observation batch."""

    def step(self, action: torch.Tensor) -> Step:
        """action: (B, act_dim), steering-like values in [-1, 1]."""
