# CDL Training: an AI coach for backing a tractor-trailer

An AI coach that teaches people to back a semi-trailer into an alley dock, the manoeuvre that fails the most
CDL skills tests. The learner drives in **American Truck Simulator (ATS)**. An expert policy's steering is blended
into theirs, and the help fades as their skill grows.

The method adapts *Learning to Coach* (L2C) from Wang et al., *AI Coaching for Accelerating Human Skill Development
with Reinforcement Learning* (CoRL 2026), which coached drone racing. Here the domain is truck backing: the expert
and the coach are trained with RL in our own lightweight simulator, calibrated against ATS telemetry, then deployed
back into ATS.

> Status: research prototype. Sim, calibration, expert, deployment loop and coaching all work. In ATS the expert
> docks and resets by itself. In simulation the learned coach (v3) adapts λ to skill, beats tuned fading (RBF) by
> 0.036 skill and ties MIA. No human pilot data has been collected yet. Project page: [`docs/index.html`](docs/index.html).

---

## What it does

```
        ATS (game)                                 Python
 ┌─────────────────────┐   telemetry 60 Hz   ┌───────────────────────────────────────────┐
 │ cdl_telemetry plugin├────── TCP JSON ────►│ ats_bridge: recorder · scorer · live map  │
 │                     │      :45890         │                                           │
 │ cdl_input plugin    │◄───── TCP JSON ─────┤ deploy: driver · expert · coach · resets  │
 │ (virtual steering,  │      :45891         │   steering = λ·expert + (1−λ)·human       │
 │  pedals, buttons)   │                     └──────────────▲────────────────────────────┘
 └─────────────────────┘                                    │ trained policies (TorchScript)
                                                ┌───────────┴──────────────┐
 scenarios/*.yaml ─► lofisim (vectorized torch) ─► rl: PPO expert, learner model, L2C coach
                     ▲ calibrated from ATS logs (calibration/)
```

1. **Reads the game.** A native SCS SDK plugin streams the tractor and trailer pose, speed, gear, inputs and rig
   geometry out of ATS at the game's fixed 60 Hz step.
2. **Drives the game.** A second plugin registers a virtual input device (steering, pedals, gear, parking
   brake), so Python can steer, creep, shift and park the truck in closed loop.
3. **Simulates the rig.** `lofisim` is a batched kinematic tractor-semitrailer model in PyTorch (about 2 M env
   steps/s on Apple MPS). It is calibrated to ATS to within a few centimetres.
4. **Trains an expert.** A PPO policy learns to back into the dock in the sim, from a planner warm start, with the
   rig and start pose randomized.
5. **Trains a coach.** A simulated learner (expert + skill-dependent noise and wrong-way steering) improves
   according to a skill model. The coach picks the blend weight λ to maximize skill gain, as in L2C.
6. **Runs in ATS.** It anchors a virtual dock in an open lot, scores attempts CDL-style, blends human and expert
   steering, and drives the rig back to the start between attempts.

### The scenario: 90° alley dock
- A tractor and empty 53 ft trailer start at C0. The dock box (3.7 m × 18 m) is off to one side at 90°, inside a
  75 × 60 m yard.
- **Checkpoints:** C0 setup → C1 trailer swung ~45° → C2 trailer entering the box → C3 final stop, straight and
  centred.
- **Recover-first rules,** like the CDL test. Mistakes cost penalty points instead of ending the attempt:
  - pull-up (a forward correction): 1 point;
  - encroachment (line or cone): 1 point;
  - jackknife warning (hitch angle > 60°): 1 point;
  - plus points for final position.
- **Rescue:** if the learner is stuck (4 pull-ups in one segment, 180 s in one segment, or hitch > 80°), the
  autopilot drives back to the previous checkpoint.
- Each attempt starts with a **drive-back** to C0. No save loading is involved.
- Every component handles forward **and** reverse driving with direction changes mid-attempt.

---

## Key technical points

**Game interface (macOS, ATS 1.62)**
- Both plugins are built **x86_64**, because ATS runs under Rosetta. Telemetry is newline-delimited JSON on
  `127.0.0.1:45890`, and the input device takes commands on `:45891`.
- The plugin serves one telemetry client, so `ats_bridge.hub` re-serves the stream on `:45892` to any number of
  readers. The client library uses the hub automatically.
- **Steering is a rate command** (measured): the semantical axis sets how fast the wheel turns, not where it
  points. The driver closes the loop on `truck.effective.steering`.
- Gear changes use up/down presses (Real automatic: R ← N → D), and each one is confirmed by
  `truck.displayed.gear`.
- The game reads the virtual device only while ATS is the frontmost window and unpaused.
- **Input safety:**
  - every input has a 200 ms watchdog;
  - every press and hold is released on disarm, disconnect, pause or reload;
  - presses are queued and confirmed against telemetry;
  - the driver enforces a geofence, a speed cap and a hitch-angle cap, and stops on stale telemetry.

**Simulation and calibration**
- Kinematic model with state (x, z, ψ₁, φ, v, δ) and parameters: wheelbase L₁, hitch offset, trailer length L₂,
  max steer, steer rate and speed response.
- Calibration replays logged ATS inputs open-loop over 5 s windows and fits the parameters by least squares. On a
  held-out drive:

  | Rig | Position RMSE | Hitch RMSE |
  |---|---|---|
  | VNL (5.0 m wheelbase) + 53 ft 3-axle van | 6.4 cm | 0.18° |
  | VNL (5.63 m wheelbase) + 53 ft 2-axle van | 2.6 cm | 0.03° |

  The pass mark is 30 cm and 3° (`calibration/RESULTS.md`).
- Fitted ranges become the domain-randomization bounds, mixed with a broader range covering 28–53 ft trailers.

**RL**
- **Expert:** PPO with a DAgger warm start from a lofisim path planner. It is rig-conditioned and robust to a
  human-like creep speed and gear-timing model. It docks in ATS with 0 pull-ups (2/2 attempts).
- **Learner model:** expert action + Boltzmann-style noise and a systematic wrong-way bias at low skill θ.
  Skill evolves by a hybrid PFA (performance factor analysis) model with sigmoid up- and down-skill
  probabilities per segment.
- **Skill model:** hybrid PFA plus a guidance term: each update scales with the learner's own control share
  (1 − mean λ^p)^κ, so full help teaches nothing (`rl/coach/RESULTS.md`).
- **Coach:** PPO on λ ∈ [0, 1], steering only, held 1 s, rewarded by expected Δθ, warm-started from an MIA rule.
  v3 also sees the learner's steering command (`data/models/deploy/coach_v3.ts`).
- **Baselines:** rule-based fading (RBF, λ 0.8 → 0 over attempts) and minimally invasive assistance (MIA).
- **Blending:** `deploy.blend` mixes the two steering commands at game frame rate, with rate limits and
  direction-change fades so λ never steps.

---

## How to use it

### Requirements
- macOS (Apple silicon is fine) or Windows. ATS from Steam, base game.
- Python 3.11 and [uv](https://docs.astral.sh/uv/). CMake and Xcode command-line tools to build the plugins.

```bash
uv sync                                   # install Python deps (torch, numpy, pyarrow, matplotlib, pyyaml)
uv run pytest -q                          # ~230 tests: sim, scorer, RL, driver (fake ATS), plugins
```

### 1. Build and install the plugins (ATS closed)
```bash
cmake -S plugin -B plugin/build && cmake --build plugin/build              # telemetry
cmake -S plugin/input -B plugin/input/build && cmake --build plugin/input/build   # input device
plugin/install_mac.sh && plugin/input/install_mac.sh
```
ATS asks you to confirm "advanced SDK features" on first start. Details: `plugin/CHANNELS.md`,
`plugin/input/README.md`.

### 2. Train in the simulator (no game needed)
```bash
uv run python -m rl.expert.train --rigs --speed mix --dagger 30 --iters 1500 --out data/models/expert.pt
uv run python -m rl.coach.train --env dock --expert data/models/expert.pt --iters 2000 --out data/models/coach.pt
uv run python -m rl.export --expert data/models/expert.pt --coach data/models/coach.pt --out data/models/deploy
uv run python -m rl.expert.evaluate --expert data/models/expert.pt --rig vnl --rules recover
```
Trained models and logs live in `data/`, which is not committed.

### 3. Calibrate the sim to your rig (in ATS, open lot, ~10 min of autopilot driving)
```bash
uv run python -m deploy.calibrate --yard-confirmed --radius 30
uv run python -m calibration data/calibration/plugin_<stamp>/attempt_001.parquet --json data/calibration/fit.json
```

### 4. Run in ATS
Use the same rig and yard every session. We use Driving Academy → module 2 → **Factory Frenzy**, which spawns a
VNL + 53 ft dry van on an empty practice ground. Full steps are in [`study/SETUP.md`](study/SETUP.md).

```bash
# anchor the virtual dock at the truck's current pose (needs ~75 x 60 m clear)
uv run python -m deploy.virtual anchor --scenario scenarios/alley_dock_v1_vnl56.yaml --yard-confirmed

# live top-down map next to the game (yard, box, cones, rig, checkpoints, penalties)
uv run python -m ats_bridge.livemap --scenario scenarios/<virtual>.yaml

# expert demo: docks, drives back to C0, docks again
uv run python -m deploy.expert --scenario scenarios/<virtual>.yaml --expert data/models/deploy/expert.ts \
    --attempts 2 --rules recover --reset drive --yard-confirmed

# coached practice: you steer with <- ->, hold up (forward) / down (reverse) to creep, release to stop;
# expert help fades 80% -> 40% -> 0
uv run python -m deploy.keycheck          # once: the terminal app needs Input Monitoring permission
uv run python -m deploy.coach --scenario scenarios/<virtual>.yaml --expert data/models/deploy/expert.ts \
    --human keys --keys left,right,up,down --direction keys --coach rbf --attempts 3 \
    --rules recover --reset drive --yard-confirmed
```
- `--direction keys`: you choose when to reverse and when to pull up. The truck creeps at `--creep` (1 m/s)
  while ↑ or ↓ is held and brakes to a stop when you let go (or hold both). To change direction, stop; the
  autopilot shifts R ← N → D for you, and every safety limit (speed cap, geofence, hitch cap, stale telemetry,
  plugin watchdog) still applies. Rescues and the drive-back to C0 between attempts stay on autopilot; keys
  held through one are ignored until released. `--stop-key space` adds an emergency stop (unbind Space in ATS).
  Without the flag (`--direction auto`) the autopilot picks the direction as before.
- Stop at any time with Esc/pause in ATS, or `uv run python -m deploy.stop` from another terminal.
- The truck only moves with `--yard-confirmed`, meaning you have checked that the area is clear.
- Every runner has a `--sim` dry run against an in-process fake ATS.

---

## Repository layout
| Path | Contents |
|---|---|
| `plugin/` | SCS SDK 1.16 telemetry plugin (`src/`) and input-device plugin (`input/`), C++, with tests |
| `ats_bridge/` | telemetry client, Parquet recorder, checkpoint scorer, telemetry hub, live map |
| `lofisim/` | vectorized tractor-trailer sim, scenario compiler, path planner, renderer |
| `calibration/` | system identification against ATS logs; `RESULTS.md` |
| `rl/` | PPO, expert, learner model (PFA), coach + baselines, export to TorchScript |
| `deploy/` | closed-loop ATS driver, drive-back resets, virtual dock, expert/coach runners, fake ATS |
| `scenarios/` | alley-dock YAML specs (single source of truth for geometry, rules and rig) |
| `study/` | session setup, consent, session runner |
| `tests/` | pytest suite |
| `CLAUDE.md`, `INTERFACES.md` | project plan by phase; shared conventions (frames, units, contracts) |

Conventions: SI units; SCS world is Y-up, projected to the x–z plane; hitch angle = trailer yaw − tractor yaw,
wrapped to (−π, π].

## Known limitations and next steps
- The learned coach ties MIA in simulation; separating them needs a learner model fitted to pilot data
  (`rl.learner.fit`, `study.pilot`). Expert v2 (`expert_v2.ts`, 99% sim success) and coach v3 are not yet tried in ATS.
- In coached mode the learner steers and, with `--direction keys`, chooses forward / reverse / stop with the
  arrow keys; the speed is a fixed creep and the autopilot does the gear shifts. Planned: full wheel and pedals
  (variable speed) on the Windows rig.
- The dock is virtual: drawn on the live map, not in the game world. Planned: a real depot bay, then a custom map.
- Trailer overhangs are not measured. No human pilot study yet.
- ATS is used for research; licensing for a study or product is pending with SCS Software.

## Reference
Wang et al., *AI Coaching for Accelerating Human Skill Development with Reinforcement Learning*, CoRL 2026
(arXiv 2606.25337). Project page: https://ai-coaching-drone-racing.github.io/
