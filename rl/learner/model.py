"""Simulated learner: expert steering + skill- and direction-dependent noise and wrong-way steering.

Paper (2606.25337, Eq. 3): Boltzmann policy approximated as a Gaussian centred on the expert action, truncated
to the action set, with spread shrinking in theta. ASSUMPTIONS (ours): the linear spread schedule, clamping
instead of truncation, AR(1) correlation, the wrong-way mode, separate forward/reverse parameters, re-drawing
the mode on a direction change, and every default number.
"""
from dataclasses import dataclass, field

import torch


@dataclass
class NoiseParams:
    """One direction of travel."""
    sigma_novice: float = 0.6  # stationary noise std at theta = 0
    sigma_expert: float = 0.03  # at theta = 1
    tau_noise: float = 0.5  # s, noise correlation time
    wrong_novice: float = 0.4  # fraction of time steering the wrong way at theta = 0
    wrong_power: float = 2.0  # p_wrong = wrong_novice * (1 - theta) ** wrong_power
    tau_wrong: float = 1.5  # s, wrong-way mode persistence

    def sigma(self, theta):
        return self.sigma_expert + (self.sigma_novice - self.sigma_expert) * (1 - theta)

    def p_wrong(self, theta):
        return self.wrong_novice * (1 - theta).clamp(0, 1) ** self.wrong_power


@dataclass
class LearnerParams:
    rev: NoiseParams = field(default_factory=NoiseParams)
    # driving forward is everyday steering: less noise, hardly any wrong-way steering
    fwd: NoiseParams = field(default_factory=lambda: NoiseParams(sigma_novice=0.25, sigma_expert=0.02,
                                                                 wrong_novice=0.03))


def decay(dt, tau):
    return torch.exp(-torch.as_tensor(dt) / torch.as_tensor(tau))


class Learner:
    """direction: (B,) tensor, -1 reverse, +1 forward, 0 neutral (keeps the last direction)."""

    def __init__(self, num_envs, dt, params: LearnerParams | None = None, seed=0, device="cpu"):
        self.p, self.dt, self.n = params or LearnerParams(), dt, num_envs
        self.device = torch.device(device)
        self.gen = torch.Generator(self.device).manual_seed(seed)
        self.noise = torch.zeros(num_envs, device=self.device)  # unit variance AR(1)
        self.wrong = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        self.dir = torch.full((num_envs,), -1, device=self.device)

    def _randn(self):
        return torch.randn(self.n, generator=self.gen, device=self.device)

    def _rand(self):
        return torch.rand(self.n, generator=self.gen, device=self.device)

    def _by_dir(self, f):
        pick = self.dir > 0
        a, b = (torch.as_tensor(f(q), device=self.device) for q in (self.p.fwd, self.p.rev))
        return torch.where(pick, a, b)

    def _track(self, direction):
        """Update the stored direction, return the mask of changes."""
        if direction is None:
            return torch.zeros_like(self.wrong)
        d = direction.sign().to(self.dir.dtype)
        changed = (d != 0) & (d != self.dir)
        self.dir = torch.where(d != 0, d, self.dir)
        return changed

    def reset(self, theta, mask=None, direction=None):
        """Draw stationary noise and mode for masked envs. direction None means reverse."""
        if mask is None:
            mask = torch.ones(self.n, dtype=torch.bool, device=self.device)
        d = torch.full_like(self.dir, -1) if direction is None else direction.sign().to(self.dir.dtype)
        self.dir = torch.where(mask & (d != 0), d, self.dir)
        self.noise = torch.where(mask, self._randn(), self.noise)
        self.wrong = torch.where(mask, self._rand() < self._by_dir(lambda q: q.p_wrong(theta)), self.wrong)

    def act(self, expert, theta, direction=None):
        """expert, theta: (B,). direction None keeps the last one. Returns clamped learner steering (B,)."""
        changed = self._track(direction)
        rho = self._by_dir(lambda q: decay(self.dt, q.tau_noise))
        self.noise = rho * self.noise + (1 - rho**2).sqrt() * self._randn()
        redraw = changed | (self._rand() > self._by_dir(lambda q: decay(self.dt, q.tau_wrong)))
        draw = self._rand() < self._by_dir(lambda q: q.p_wrong(theta))
        self.wrong = torch.where(redraw, draw, self.wrong)
        mean = torch.where(self.wrong, -expert, expert)
        return (mean + self._by_dir(lambda q: q.sigma(theta)) * self.noise).clamp(-1, 1)
