"""Skill-dependent gear timing: which way the simulated human drives (steering is not decided here).

Novices notice a needed pull-up late, pull up without need, and pull forward too short a distance. Any driver
may first pull forward to position. Entirely our ASSUMPTION; every number is a guess until pilot data exists.
"""
from dataclasses import dataclass, replace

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


def stop_rule(env):
    """lofisim.env.HumanSpeed's stop rule on a DockEnv's current state -> (park, over), (B,) bool.

    park: stop now, early enough to coast to C3's target depth (speed lag + braking distance) and centred.
    over: backed past the end of the box; ease forward. Skill-independent, like HumanSpeed's.
    """
    from lofisim import kinematics as K
    err, c3 = env.sc.trailer_errors(env.state, env.params), env.sc.spec["checkpoints"]["C3"]
    v = env.state[:, K.V].abs()
    coast = v * env.params.speed_tau + v * v / (2 * env.params.accel_max)
    ok = err["lateral"].abs() < c3["max_lateral"]
    park = ok & ((err["depth"] + coast > c3["min_depth"] + 0.6) | (err["depth"] > c3["min_depth"] + 0.1))
    over = err["depth"] > env.sc.box_depth - 0.1
    return park & ~over, over


class StopAwareGear(SkillGear):
    """SkillGear with HumanSpeed's stop decision (default for coach training and evaluation).

    Why: SkillGear's own "parked" signal stops as soon as the trailer rear is 0.3 m past C3's min depth, with no
    coasting allowance and no rule for backing past the end of the box. The rig coasts 0.5-3.4 m after the stop
    decision, so ~28 % of SkillGear attempts stopped past the 18 m box end and then stood still until the segment
    rescue (repeat, then attempt timeout), capping any steering policy at ~0.72 success (found by the expert work,
    rl/expert/RESULTS.md). That distorted the coach's skill events independently of lam. Every other SkillGear
    behaviour (late, short and spurious pull-ups, positioning moves) is unchanged. ASSUMPTION: every driver, novice
    or not, sees the end of the box and does not leave the rig standing past it.
    """

    def __init__(self, env, num_envs, dt, params=None, seed=0, device="cpu"):
        super().__init__(num_envs, dt, params, seed, device)
        self.env = env

    def stop_rule(self):
        return stop_rule(self.env)

    def __call__(self, theta, s):
        park, over = self.stop_rule()
        mode = super().__call__(theta, replace(s, parked=park))
        return torch.where(over & ~self.pulling, 1, mode)


GEARS = ("stopaware", "skill")


def use_stop_aware(adapter, seed=0):
    """Swap a DockAdapter's SkillGear (speed skill or mix) for StopAwareGear, in place. Returns the adapter.
    Adapters without a gear model (speed human, toy envs) are returned unchanged."""
    g = getattr(adapter, "gear", None)
    if g is not None and not isinstance(g, StopAwareGear):
        adapter.gear = StopAwareGear(adapter.env, adapter.num_envs, adapter.dt, g.p, seed, adapter.device)
    return adapter
