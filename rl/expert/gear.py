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
from rl.learner.gear import (  # the shared rule lives in rl.learner.gear
    StopAwareGear,
    stop_rule,
    use_stop_aware,
)

__all__ = ["StopAwareGear", "stop_rule", "use_stop_aware"]
