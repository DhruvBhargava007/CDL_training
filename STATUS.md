# Project status: done, in progress, and left

Last updated 2026-12-03. Update this file whenever an item changes state. Numbers are from simulation (lofisim) or the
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

## Recent results and next steps
| Item | Target | Final result | Next step |
|---|---|---|---|
| expert_v4: obstacle-aware (16 clearance rays, `lofisim/rays.py`; `rl/expert/train_obst.py`) | ≥95% success when routed, 0 contacts | **Negative.** Expert alone with obstacles: 91.9% / 20.8% contact (v3_1: 93.4% / 21.2%). Full system with online search + guard: 77.4% when routed, 0 contacts (best remains v2 + library + guard: **86.8%**, 0 contacts). Deploy keeps expert_v3_1 as default. **v4c (search teacher + pull-up trigger): 80.4% vs v3_1 77.7%, same arguments, within noise.** | Larger benchmark (n ≥ 1000, paired) before switching; then train with the precise handoff's noise (this benchmark's tracker hands off at p95 1.2 m / 12°, far worse than `deploy/route_drive.py`'s 0.09 m / 1.9°) |
| Precise handoff (final approach in the route follower, `deploy/route_drive.py`) | ≤0.15 m / ≤1° yaw / ≤1° hitch | ✅ p95 0.09 m / 1.9° / 1.9° (20 starts); yaw/hitch above 1° are accepted up to 2° (stricter redo cost 4× the set-up time) | Measure in ATS |
| Council Bluffs slot 7 through `deploy.auto` | docks | ✅ in the fake game after the steer-rate fix: 2/2 (earlier time-outs came from the fake's too-slow steering) | Try in ATS; set-up takes ~520 s (planner retries in the tight lot) |
| Factory Frenzy through `deploy.auto` | docks | ✅ docked end to end with v3_1 (308 s, 1 pull-up, 0 rescues) | — |

## ATS session 2026-12-03 (Factory Frenzy, expert_v3_1)
- **Docked in ATS: success in 99.6 s, 0 pull-ups, 0 encroachments, 0 rescues** at `--creep 0.5`, started from wherever
  the truck stood (scenario start = the current pose, no set-up drive). Log: `data/deploy/expert_20261203_195300/`.
- **At the default 1 m/s creep it looped** from a nearby start (simulation: 99.6% success): the trailer overshot on
  every re-back (hitch about -30° → +27°), every entry was misaligned, and it made 4 identical pull-ups 34 s apart
  (stopped by hand). Cause: ATS's slow rate-steering (about 3 s lock to lock) against an expert that swings full
  lock. lofisim's steering lag is too optimistic for ATS at 1 m/s. **Next:** calibrate lofisim's steering lag/rate
  against this log and the earlier ATS runs, then re-check 1 m/s; until then use `--creep 0.5` in ATS.
- **How to run the expert from wherever the truck stands (what worked on 2026-12-03):** ATS open in Factory Frenzy,
  windowed, rig parked inside the yard (the blue area on the roaming map) with the trailer roughly straight.
  1. Get the dock scenario once (it writes `scenarios/alley_dock_v1_vnl56_auto_<stamp>.yaml`; nothing moves):
     `uv run --no-sync python -m deploy.auto --lesson training_course --radius 160`
  2. Rewrite its start to the truck's current pose (writes `<scenario>_here.yaml`):
     ```bash
     S=scenarios/alley_dock_v1_vnl56_auto_<stamp>.yaml
     uv run --no-sync python -c "
     import sys, yaml; from deploy.auto import telemetry_pose, scenario_pose
     src = sys.argv[1]; spec = yaml.safe_load(open(src))
     x, z, yaw, h = scenario_pose(spec, telemetry_pose())
     spec['start'] = {**spec['start'], 'tractor_rear_axle': [x, z], 'tractor_yaw': yaw, 'hitch': h}
     yaml.safe_dump(spec, open(src.replace('.yaml', '_here.yaml'), 'w'), sort_keys=False)" $S
     ```
  3. Optional simulation check from this pose (~30 s; look at `success` under `all`; 0.99 on 2026-12-03):
     `uv run --no-sync python -m rl.expert.evaluate --scenario ${S%.yaml}_here.yaml --expert data/models/deploy/expert_v3_1.ts --n 256 --rig scenario --gear stopaware`
  4. Run, then click into ATS within the 15 s countdown and leave it in front (Esc in ATS stops):
     `uv run --no-sync python -m deploy.expert --scenario ${S%.yaml}_here.yaml --expert data/models/deploy/expert_v3_1.ts --yard-confirmed --creep 0.5 --delay 15`
  The route phase is skipped (start = current pose), so the expert backs in straight away. Use a fresh `_here` file
  after moving the truck.
- **Problems found on the way:**
  - The lesson spawn was 122 m from the dock, past the default 120 m pickup radius (`--radius 160` needed).
  - The academy dock's yard is only a fallback 75 × 71 m box (no paved area in the map data). A start with the
    rig outside it gets "no route".
  - The runner's route planning gives up after 15 s (`RouteDriveConfig.plan_timeout`) even where `deploy.auto`
    found a route in 29 s.
  - Runs abort with "game is not polling this device" whenever ATS is not the front window (e.g. while typing in
    the terminal). ATS has no setting to read input in the background: neither `config.cfg` nor the game binary
    has one.
  - Cones are soft markers: the planned route and set-up pose cross the course's cone rows, and the expert does
    not see cones.
- **Tooling:** `CDL_MAP_GEOMETRY` places the live map window, and windows on the fake game are titled
  `[fake game <port>]`.

## Resolved 2026-12-02 (from the 2026-12-01 in-flight list)
- **Precise handoff:** p95 0.09 m / 1.9° / 1.9° (`deploy/route_drive.py` PrecisionApproach, `deploy/handoff_stats.py`,
  `data/route/handoff_noise.json`). Factory Frenzy through `deploy.auto`: docked, 276 s (set-up 135 s).
- **Steering-lag gap: fixed; the fake game was wrong.** Command → effective steering lag: ATS 0.45–0.70 s (3 logged
  runs), fake game 0.85–0.90 s at its old 0.47/s steer rate, lofisim 0.30–0.60 s. Fake steer rate is now ATS's
  0.625/s (lag 0.60–0.75 s). `choose_setup` adds 0.2 s of lag (`DEPLOY_STEER_DELAY`). Details:
  `data/runs/expert_v3/HANDOFF_RESULTS.txt`.
- **Council Bluffs slot 7 docks after the fix:** fake game 2/2 through `deploy.auto` (638 s / 6 pull-ups / 1 rescue;
  576 s / 0 pull-ups; set-up ~520 s); simulation set-up check 0.95. So the "no room to pull up" refusal
  (`lofisim.multi.pullup_room`) is **off by default** (`--min-pullup-room` to enable).
- **expert_v4b collapse diagnosed: two design bugs, not wiring.** (1) Its direction head chose reverse/stop/forward
  every step, but the scripted gear rule it imitates has memory (a pull-up continues until 14 m from where it began),
  so the head aborted pull-ups early and dithered (original layout 11%, 4–6 pull-ups). (2) The search teacher started
  its plan rollouts with a fresh rule state, so states in the middle of a pull-up were labelled "reverse". Steering
  alone was fine: v4b with the scripted gear matches or beats v3_1 (obstacles 88.6% vs 89.0%, tight + noisy 86.7% vs
  84.6%, Council Bluffs noisy 33% vs 27%). Fixes: the teacher copies the rule state; the head now only **triggers**
  pull-ups (`TriggerOverride`; the rule ends them), in training, `--eval` and `run_route`. The existing v4b head used as
  a trigger: original 98%, obstacles 73% (contact 12.6% vs 19.7%).
- **expert_v4c** (retrained with both fixes, `data/models/deploy/expert_v4c.ts`, trigger when p > 0.85):
  - Full system (`rl.expert.anywhere`, 192 starts, ≤6 obstacles, sweeps + online search + guard; the same arguments
    for each expert): **80.4% when routed** (68.2% overall), 0 contacts, 2.1% time-outs. v3_1 under the same arguments:
    77.7% (67.2%), 0 contacts, 4.2%. v4b: 15.3%. The +2.7 points is within noise (SE ≈ 3 points), so the deploy
    default stays expert_v3_1.
  - Expert alone, by trigger threshold, with obstacles (success / contact): p > 0.5 62% / 8%, 0.7 83% / 11%, 0.85
    88% / 14%, 0.95 89% / 20%; v3_1 89% / 20%. The head trades success for fewer contacts, and no threshold beats
    v3_1 on both. `data/runs/expert_v4/eval_v4c*.json`, `data/route/eval_E_{v4c,v3_1}_online_guard.json`.
- **Tests:** full suite 434 passed, 1 skipped on the WIP commit (2026-12-02); + `tests/test_trigger_override.py`.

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
- [ ] Expert v3_1 in ATS: ✅ docked from the current pose at 0.5 m/s (2026-12-03); still to do: the route phase + precise handoff in ATS, and 1 m/s after the steering-lag calibration.
- [ ] Coached run with a person on the arrow keys, inputs window recorded.
- [ ] Earlier open item: the coached-run drive-back jackknife (Nov) — re-check with the new route-based rescue.

Needs people / hardware / outside:
- [ ] Phase A pilot (12–16 novices + 3–4 experienced drivers) to fit the learner model and the belief; Phase B arm comparison.
- [ ] Windows rig with wheel, pedals and force feedback (variable speed instead of fixed creep).
- [ ] Research-use licence from SCS Software (pending).

## Test suite
2026-12-02: **434 passed, 1 skipped, 0 failed** on the WIP commit; after it, `test_trigger_override` (new),
route/anywhere/auto tests: 29 passed. 2026-12-01 (evening): 434 passed (`uv run --no-sync pytest -q --ignore=tests/test_ats_map_integration.py`;
the integration test needs `CDL_ATS_DIR`). The earlier rescue/keys regression is fixed.

## Known caveats
- ATS telemetry has no sensors: obstacles come from the game's map files (or capture), and painted lines and building
  interiors inside prefabs are not in the data.
- Telemetry does not say which map is loaded: academy lessons need `--lesson`.
- Usage-limit cutoffs interrupted agents several times; results above are from their final saved reports.
