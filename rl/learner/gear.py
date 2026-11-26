"""Skill-dependent gear timing: which way the simulated human drives (steering is not decided here).

Novices notice a needed pull-up late, pull up without need, and pull forward too short a distance. Any driver
may first pull forward to position. Entirely our ASSUMPTION; every number is a guess until pilot data exists.
"""
from dataclasses import dataclass

import torch


@dataclass
class GearSignals:
    """Per-env facts about the maneuver, all (B,) except pos (B, 2)."""
    pos: torch.Tensor  # tractor reference point, m
    hitch: torch.Tensor  # |hitch|, rad
    misaligned: torch.Tensor  # bool: lined up badly at the box opening
    parked: torch.Tensor  # bool: deep enough and centred, so stop
    forward_clear: torch.Tensor  # bool: room ahead
    fresh: torch.Tensor  # bool: at the very start of an attempt
    reverse_gear: torch.Tensor  # bool


@dataclass
class GearParams:
    hitch_expert: float = 0.80  # rad, |hitch| that triggers a pull-up at theta = 1
    hitch_novice: float = 0.95  # at theta = 0
    delay_novice: float = 2.0  # s of reaction delay at theta = 0, none at theta = 1
    spurious_rate: float = 0.02  # unnecessary pull-ups per s of reversing at theta = 0
    pull_dist: float = 14.0  # m at theta = 1
    pull_frac_novice: float = 0.5  # fraction of it at theta = 0
    position_prob: float = 0.5  # chance of a forward positioning move before the first reverse
    position_max: float = 4.0  # m, uniform
    min_pull: float = 1.0  # m
    hitch_release: float = 0.15  # rad, done straightening


class SkillGear:
    def __init__(self, num_envs, dt, params: GearParams | None = None, seed=0, device="cpu"):
        self.n, self.dt, self.p = num_envs, dt, params or GearParams()
        self.device = torch.device(device)
        self.gen = torch.Generator(self.device).manual_seed(seed)
        z = torch.zeros(num_envs, device=self.device)
        self.pulling, self.by_hitch = z.bool(), z.bool()
        self.wait, self.goal, self.start = z.clone(), z.clone(), torch.zeros(num_envs, 2, device=self.device)
        self.pending = torch.ones_like(self.pulling)  # positioning move not decided yet

    def _rand(self):
        return torch.rand(self.n, generator=self.gen, device=self.device)

    def reset(self, mask=None):
        if mask is None:
            mask = torch.ones_like(self.pulling)
        self.pulling = self.pulling & ~mask
        self.by_hitch = self.by_hitch & ~mask
        self.wait = torch.where(mask, 0.0, self.wait)
        self.pending = self.pending | mask

    def __call__(self, theta, s: GearSignals):
        """Wanted motion (B,): -1 reverse, +1 forward, 0 stop."""
        p, nov = self.p, 1 - theta
        first = self.pending & s.fresh & s.forward_clear & (self._rand() < p.position_prob)
        self.pending = torch.zeros_like(self.pending)
        # the threshold must hold for the reaction delay; a much larger delay than the danger builds = late
        need_h = s.hitch > p.hitch_expert + (p.hitch_novice - p.hitch_expert) * nov
        need = (need_h | s.misaligned) & ~self.pulling & ~s.parked
        self.wait = torch.where(need, self.wait + self.dt, 0.0)
        noticed = need & (self.wait > p.delay_novice * nov)
        spurious = (s.reverse_gear & ~self.pulling & ~s.parked
                    & (self._rand() < p.spurious_rate * nov * self.dt))
        # no forward room is not a failure: keep reversing
        begin = (first | ((noticed | spurious) & s.forward_clear)) & ~self.pulling
        goal = torch.where(first, p.position_max * self._rand(),
                           p.pull_dist * (p.pull_frac_novice + (1 - p.pull_frac_novice) * theta))
        self.goal = torch.where(begin, goal.clamp(min=p.min_pull), self.goal)
        self.start = torch.where(begin[:, None], s.pos, self.start)
        self.by_hitch = torch.where(begin, need_h & ~s.misaligned & ~first, self.by_hitch)
        self.pulling = self.pulling | begin
        gone = (s.pos - self.start).norm(dim=-1)
        over = ((gone > self.goal) | ~s.forward_clear
                | (self.by_hitch & (s.hitch < p.hitch_release) & (gone > p.min_pull)))
        self.pulling = self.pulling & (begin | ~over)
        mode = torch.where(self.pulling, 1, -1)
        return torch.where(s.parked & ~self.pulling, 0, mode)
