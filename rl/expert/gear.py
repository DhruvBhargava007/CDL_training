"""Stop-aware SkillGear for expert training and evaluation (opt-in: --gear stopaware).

Why: rl.learner.gear.SkillGear stops ("parked") as soon as the trailer rear is 0.3 m past C3's min depth and
centred, with no allowance for coasting and no rule for backing past the end of the box. With the training creep
and speed-response ranges the rig coasts 0.5-3.4 m after the stop decision, so about 28% of SkillGear attempts stop
with the rear past box depth (18 m), outside C3's tolerance, and then stand still forever: the 180 s segment rescue
restores C2, the same stop repeats, and the attempt times out (rl/expert/RESULTS.md). Steering cannot change this,
so it caps the expert's success under --speed skill/mix regardless of the policy.

StopAwareGear keeps every SkillGear behaviour (late and short pull-ups, spurious pull-ups, positioning moves) and
replaces only the stop decision with lofisim.env.HumanSpeed's rule: stop early enough to coast to the target depth,
and ease forward when backed past the end of the box. ASSUMPTION: every driver, novice or not, sees the end of the
box and does not leave the rig standing past it; the stop rule is skill-independent, like HumanSpeed's.
"""
from dataclasses import replace

import torch

from lofisim import kinematics as K
from rl.learner.gear import SkillGear


class StopAwareGear(SkillGear):
    def __init__(self, env, num_envs, dt, params=None, seed=0, device="cpu"):
        super().__init__(num_envs, dt, params, seed, device)
        self.env = env

    def stop_rule(self):
        """(park, over) (B,) bool, HumanSpeed's stop rule on the env's current state."""
        e = self.env
        err, c3 = e.sc.trailer_errors(e.state, e.params), e.sc.spec["checkpoints"]["C3"]
        v = e.state[:, K.V].abs()
        coast = v * e.params.speed_tau + v * v / (2 * e.params.accel_max)
        ok = err["lateral"].abs() < c3["max_lateral"]
        park = ok & ((err["depth"] + coast > c3["min_depth"] + 0.6) | (err["depth"] > c3["min_depth"] + 0.1))
        over = err["depth"] > e.sc.box_depth - 0.1
        return park & ~over, over

    def __call__(self, theta, s):
        park, over = self.stop_rule()
        mode = super().__call__(theta, replace(s, parked=park))
        return torch.where(over & ~self.pulling, 1, mode)


def use_stop_aware(adapter, seed=0):
    """Swap a DockAdapter's SkillGear (speed skill or mix) for StopAwareGear, in place. Returns the adapter."""
    g = adapter.gear
    if g is not None:
        adapter.gear = StopAwareGear(adapter.env, adapter.num_envs, adapter.dt, g.p, seed, adapter.device)
    return adapter
