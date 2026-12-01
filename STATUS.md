# Project status: done, in progress, and left

Last updated 2026-12-01. Update this file whenever an item changes state. Numbers are from simulation (lofisim) or the
fake game (`deploy.fake_server`) unless they say ATS. Nothing below has been tried with real learners.

## Done
| Area | What works | Evidence |
|---|---|---|
| Game interface | Telemetry + input plugins, watchdogs, hub, live map, inputs window (human vs machine steering, λ share) | Expert docked in ATS 2/2 (Nov), expert demo recorded 2026-11-30 (58 s, 0 pull-ups) |
| Offline development | `deploy.fake_server`: same protocols as the ATS plugins; ports via `CDL_PORT_BASE` | `tests/test_fake_server.py` |
| Dock from anywhere | Hybrid-A* route (`lofisim/route.py`) → handoff → expert; replaces the drive-back that looped in ATS | 99.2% from random yard starts (no obstacles); `deploy.expert`/`coach` start wherever the truck is |
| Road routes | Drivable region from the game's roads + lots; two-stage route (road corridor + planner); swept-path check; medians as obstacles | 370 m road → lot → docked (fake game, 0 encroachments) |
| Map pickup | `ats_map/`: pure-Python reader of the installed game files; slots, obstacles (with kinds), yard | All 656 USA sectors decode; Factory Frenzy start within 7 m |
| One-command pipeline | `deploy.auto` (pose → map → scenario → checks → route → run) and `deploy.roam` (map follows the truck, n/p/Enter to pick a target) | `tests/test_auto.py`; road docking frames in `data/deploy/roam/` |
| Obstacles | Schema (rect/circle, scenario or world frame), collision everywhere, soft markers (cones, kerbs = penalties) vs hard obstacles, capture tool fallback | 0 contacts in 192 random obstacle layouts |
| Slot shapes | expert_v3_1: any width 3.3–7.6 m, depth 15–30 m, 90°/angled, driver/blind side, neighbours, no cones | 97.2% held-out layouts; original layout 99.8%; Factory Frenzy 99.6% |
| Coach v4 | Learner population, recursive skill belief, MIA-style action head | Beats none / RBF / always-expert / v3; ties tuned MIA (paired 95% CI) |
| Validation plan | `study/COACH_VALIDATION_PROTOCOL.md` | — |

## In progress (agents were running when this was written)
| Item | Owner area | Target | Last result |
|---|---|---|---|
| expert_v4: obstacle-aware (clearance rays) + trained on handoff noise and tight yards | `lofisim/rays.py`, `rl/expert/train_obst.py` | ≥95% success when routed, 0 contacts | v3 with guard: 86.8%, 0 contacts |
| Precise handoff (final approach in the tracker) | `deploy/route_drive.py`, Tracker | ≤0.15 m / ≤1° yaw / ≤1° hitch at handoff | 0.35 m / 1.5° / 2.5° typical |
| Council Bluffs end to end through `deploy.auto` | pipeline | docks | times out: handoff error + yard ends 5 m past the lane |
| Coach on the real task (start anywhere, varied slots, obstacles) | `rl/coach/*` (v5) | L2C separates from MIA, or an honest tie | benchmark running |

## Left (not started or blocked)
Software, no game needed:
- [ ] expert_v4 → deploy (`deploy/dock.py` contract feed) once trained.
- [ ] Retrain the coach with expert_v3_1/v4 guidance and the route phase (coach_v4 bakes in an older expert).
- [ ] PPO fine-tuning degrades DAgger experts: cause not found (suspect loss of recovery coverage).
- [ ] 19 obstacle layouts "undockable by our methods" (obstacle across/beside the slot mouth): decide whether to support.
- [ ] Planner speed: p95 planning ~70 s with obstacles over up to 4 tries.
- [ ] 28 ft trailer (95.7%) and placeholder 53 ft rig (93%) below the study rig (99.5%).
- [ ] Commit the sweep-library cache policy (`data/route/lib/`, not in git) and document rebuild times.

Needs ATS (on this Mac):
- [ ] Run `deploy.auto --roam` live: check map pickup against the screen (obstacles complete? slot where expected?).
- [ ] `--from-telemetry` path of `ats_map.scenario` (never run live).
- [ ] Expert v3_1 + route phase in ATS; compare handoff error and steering response with the fake game.
- [ ] Coached run with a person on the arrow keys, inputs window recorded.
- [ ] Earlier open item: the coached-run drive-back jackknife (Nov) — re-check with the new route-based rescue.

Needs people / hardware / outside:
- [ ] Phase A pilot (12–16 novices + 3–4 experienced drivers) to fit the learner model and the belief; Phase B arm comparison.
- [ ] Windows rig with wheel, pedals and force feedback (variable speed instead of fixed creep).
- [ ] Research-use licence from SCS Software (pending).

## Test suite
2026-12-01 snapshot: 432 passed, 1 skipped, 1 failed — `tests/test_deploy_keys.py::test_rescue_stays_autopilot_and_keys_resume_after_release`
(no rescue fires; regression from in-progress handoff work in `deploy/route_drive.py`, being fixed).

## Known caveats
- ATS telemetry has no sensors: obstacles come from the game's map files (or capture), and painted lines and building
  interiors inside prefabs are not in the data.
- Telemetry does not say which map is loaded: academy lessons need `--lesson`.
- Usage-limit cutoffs interrupted agents several times; results above are from their final saved reports.
