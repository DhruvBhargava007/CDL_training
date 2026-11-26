"""Hybrid PFA skill dynamics.

Paper: on success, up with prob aS(theta), down with bS(theta), else unchanged; on failure, up with aF(theta)
(no failure down-skill). Each rate is a sigmoid with slope and offset; aS and bS fall with theta, aF rises;
parameters are randomized per training episode. ASSUMPTIONS (ours): the step size, all ranges, and scaling
aS, bS down together if they sum above 1.
Only segment success and failure drive skill. Pull-ups are not events here and never count as failures.
"""
import torch

# Ranges keep aS + bS <= 1 so the scaling in rates() stays inactive and the trends stay monotone.
# order of the 6 parameters: slope, offset for aS, bS, aF. Slopes are magnitudes.
NAMES = ("aS_slope", "aS_offset", "bS_slope", "bS_offset", "aF_slope", "aF_offset")
DEFAULT_RANGES = torch.tensor([[3.0, 6.0], [0.1, 0.4], [6.0, 10.0], [-0.6, -0.4], [3.0, 8.0], [0.6, 1.2]])
STEP = 0.1


def rates(theta, params):
    """theta (...,), params (..., 6) -> (aS, bS, aF), each in [0, 1] with aS + bS <= 1."""
    ks, os_, kb, ob, kf, of = params.unbind(-1)
    a = torch.sigmoid(-ks * (theta - os_))
    b = torch.sigmoid(-kb * (theta - ob))
    z = (a + b).clamp(min=1.0)
    return a / z, b / z, torch.sigmoid(kf * (theta - of))


def sample_params(n, gen=None, ranges=DEFAULT_RANGES, device="cpu"):
    r = ranges.to(device)
    return r[:, 0] + (r[:, 1] - r[:, 0]) * torch.rand(n, 6, generator=gen, device=device)


def transition(theta, success, failure, params, u, step=STEP):
    """One event update. u: uniform (B,). Failure takes precedence over success. Theta stays in [0, 1]."""
    a, b, f = rates(theta, params)
    ok = success & ~failure
    up = (ok & (u < a)) | (failure & (u < f))
    down = ok & (u >= a) & (u < a + b)
    return (theta + step * (up.float() - down.float())).clamp(0, 1)


class SkillPFA:
    def __init__(self, num_envs, ranges=DEFAULT_RANGES, step=STEP, seed=0, device="cpu"):
        self.n, self.ranges, self.stepsize = num_envs, ranges, step
        self.device = torch.device(device)
        self.gen = torch.Generator(self.device).manual_seed(seed)
        self.theta = torch.zeros(num_envs, device=self.device)
        self.params = torch.zeros(num_envs, 6, device=self.device)
        self.reset()

    def reset(self, mask=None):
        """theta ~ U[0, 1] (paper, Alg. 1) and fresh sigmoid parameters for masked envs."""
        if mask is None:
            mask = torch.ones(self.n, dtype=torch.bool, device=self.device)
        th = torch.rand(self.n, generator=self.gen, device=self.device)
        pa = sample_params(self.n, self.gen, self.ranges, self.device)
        self.theta = torch.where(mask, th, self.theta)
        self.params = torch.where(mask[:, None], pa, self.params)

    def update(self, success, failure):
        u = torch.rand(self.n, generator=self.gen, device=self.device)
        self.theta = transition(self.theta, success, failure, self.params, u, self.stepsize)
        return self.theta
