# Shared contracts
- Geometry and conventions: `ats_bridge/geometry.py` and `scenarios/*.yaml`. Yaw CCW from north; forward = (-sin yaw, -cos yaw) in (x, z); steering positive = left; hitch = trailer yaw - tractor yaw.
- Pose reference is the tractor rear-axle centre. `rig` in the YAML seeds lofisim.
- Kinematics: yaw1' = v tan(d)/L1; yaw2' = v sin(yaw1-yaw2)/L2 + (h/L2) cos(yaw1-yaw2) yaw1' where the hitch is h *ahead* of the rear axle (check this sign by deriving it).
- Checkpoints must be crossed in order. C3 needs a stop; failures: yard, cone contact, hitch limit, timeout. Pull-up = forward motion after reverse motion in one attempt.
- Steering commands are normalized [-1, 1]. Executed = lam*expert + (1-lam)*learner.
- theta and lam are in [0, 1]. Batched torch functions take and return tensors with leading batch dimension B.
- `truck.wheel.steering.0` is the LEFT wheel (Ackermann): never treat it as the bicycle angle; combine left and right.

## Requirement: multi-point maneuvers
Real drivers position, back, stop, pull forward and re-back, often several times. Every component must support forward AND reverse driving with direction changes mid-attempt (sim, calibration, scorer, expert, learner, coach, belief, blending, study runner). Pull-ups are counted, never treated as failures. The human owns speed and gear, so policies must observe the direction of travel.

## Rules: recover first (2026-11-25, see CLAUDE.md "The scenario")
Mistakes are penalty events, not resets: pull-up, encroachment (any footprint over the yard/box line or touching a cone), jackknife warning (|hitch| > failure.jackknife_warn). Rescue when stuck (rescue.max_pullups_per_segment pull-ups without the next checkpoint, rescue.max_segment_s, or |hitch| > rescue.hard_hitch): the rig returns to the previous checkpoint snapshot/pose. Attempt ends on success, failure.time_limit_s, or leaving yard.hard_bounds. Reset = autopilot drive-back in ATS; snapshot restore in lofisim.
