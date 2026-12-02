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
| Coach v5 (real task) | Start anywhere → route (tracker guidance) → varied slot with obstacles (expert_v3_1); `coach_v5.ts`; deploy passes route phase, slot geometry, rescues, block length, pre-test belief prior | Held-out layouts: beats none (+0.033 ± 0.005 retained skill) / RBF (+0.040) / always-expert / v3; **ties MIA** (+0.002 ± 0.004) and mia_fade (+0.004 ± 0.004); 52 % of simulated learners still hit the skill ceiling unassisted (`rl/coach/RESULTS.md`) |
| Validation plan | `study/COACH_VALIDATION_PROTOCOL.md` | — |

## Stopped at the weekly usage limit (resets 2026-12-06 05:00 ET); pick up from here
| Item | Target | Final result | Next step |
|---|---|---|---|
| expert_v4: obstacle-aware (16 clearance rays, `lofisim/rays.py`; `rl/expert/train_obst.py`) | ≥95% success when routed, 0 contacts | **Negative.** Expert alone with obstacles: 91.9% / 20.8% contact (v3_1: 93.4% / 21.2%). Full system with online search + guard: 77.4% when routed, 0 contacts (best remains v2 + library + guard: **86.8%**, 0 contacts). Deploy keeps expert_v3_1 as default. | Stronger DAgger teacher: v3_1 from the best per-layout set-up pose (online search), plus pull-up decisions, with off-policy labels around it. The steering-only shield changed ~2% of labels. |
| Precise handoff (final approach in the route follower, `deploy/route_drive.py`) | ≤0.15 m / ≤1° yaw / ≤1° hitch | Achieved once at Council Bluffs: 0.02 m / 0.95° / 1.0°; other tries 0.10 m / 2.9° / 6.3° then "back 20 m and again"; set-up took 126–519 s | Measure the error distribution over many starts; cap retries |
| Council Bluffs slot 7 through `deploy.auto` | docks | **Times out even with a precise handoff** (19–21 pull-ups, 4–5 rescues). The lot ends 5 m past the lane, so there is no room to pull forward. v4 with handoff noise: 41%. | Treat as not dockable for now: `deploy.auto` should refuse when no candidate set-up pose reaches ≥0.8 in simulation **with handoff noise**; check the real drivable area in ATS |
| Factory Frenzy through `deploy.auto` | docks | ✅ docked end to end with v3_1 (308 s, 1 pull-up, 0 rescues) | — |

## In flight when the usage limit hit (2026-12-01 ~21:10 ET) — verify first next session
- **Precise handoff + honest refusal (done, uncommitted until this commit):** handoff p95 0.09 m / 1.9° / 1.9°
  (`deploy/route_drive.py` PrecisionApproach, `deploy/handoff_stats.py`, `data/route/handoff_noise.json`). `deploy.auto`
  refuses Council Bluffs slot 7 ("no room to pull up", `lofisim.multi.pullup_room` < 4 m); Factory Frenzy docks (276 s).
- **Steering-lag gap (unfinished):** 0.8 s fake game vs 0.3 s lofisim (ATS reference not yet measured). Small edits to
  `deploy/fake_server.py` and `deploy/ats_driver.py` are in this commit, unverified. Next: measure ATS logs in
  `data/calibration/`, fix whichever model is wrong, re-check Council Bluffs sim vs fake.
- **expert_v4b, stronger teacher (unfinished):** `rl/expert/teacher_search.py`, `rl/expert/train_obst2.py`. First benchmark
  (`data/route/eval_E_v4b_online_guard.json`) gives 15.3% success when routed — almost certainly a wiring bug (steer + direction
  output), not a real result. Do not use v4b; deploy default stays expert_v3_1.
- **Tests not re-run on this commit.** Last full run (before these edits): 434 passed. Run the full suite first.

## Left (not started or blocked)
Software, no game needed:
- [ ] Coach: v5 was trained with expert_v3 guidance, and is evaluated and exported with expert_v3_1. Retrain with v3_1/v4 if the guidance changes materially. Separating the learned coach from MIA needs learner and learning rates fitted to pilot data, since the simulated learners saturate.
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
2026-12-01 (evening): **434 passed, 1 skipped, 0 failed** (`uv run --no-sync pytest -q --ignore=tests/test_ats_map_integration.py`;
the integration test needs `CDL_ATS_DIR`). The earlier rescue/keys regression is fixed.

## Known caveats
- ATS telemetry has no sensors: obstacles come from the game's map files (or capture), and painted lines and building
  interiors inside prefabs are not in the data.
- Telemetry does not say which map is loaded: academy lessons need `--lesson`.
- Usage-limit cutoffs interrupted agents several times; results above are from their final saved reports.
