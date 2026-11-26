# CLAUDE.md — AI Truck-Backing Coach (ATS + Learning to Coach)

## Project in one paragraph
We are building an AI coach that teaches people to back a tractor-trailer, adapting the
"Learning to Coach" (L2C) method from *AI Coaching for Accelerating Human Skill Development
with Reinforcement Learning* (Wang et al., CoRL 2026; drone racing). The human drives in
**American Truck Simulator (ATS)**. The coach blends an expert policy's steering into the
human's steering and backs off as their skill grows. Both the expert and the coach are trained
with RL in a **lightweight simulator we write ourselves**, calibrated against ATS telemetry.
Then they are deployed in ATS and tested with real learners.

## The scenario: 90° alley dock
A tractor with an empty 53 ft trailer starts at a fixed setup point in an empty yard, with no
traffic. A marked dock box sits off to one side at 90°. At idle-creep speed, the driver backs
the trailer into the box so it ends up straight and centred, without hitting the boundary cones
or jackknifing.

- **Checkpoints (L2C "gates"):** C0 setup point → C1 trailer swung ~45° → C2 trailer entering
  box → C3 final stop.
- **Recover first (decided 2026-11-25, a deliberate departure from the paper):** real drivers
  position, back, stop, pull forward and re-back, and the CDL skills test scores pull-ups and
  encroachments with penalty points instead of ending the attempt. So mistakes are **penalties**
  and the learner recovers (with the coach's help); they do not reset the attempt.
  - **Penalty events:** pull-up (forward correction), encroachment (tractor or trailer over a
    boundary line or touching a cone), jackknife warning (|hitch| > 60°, tune).
  - **Rescue (stuck):** too many pull-ups without reaching the next checkpoint (start at 4),
    too long in one segment, or |hitch| > hard limit (start at 90°) → the autopilot drives the
    rig back to the previous checkpoint pose and the learner retries that segment. Thresholds are
    guesses until the pilot data exists.
  - **Attempt ends:** success (C3), attempt time limit, or leaving the yard (hard stop). Then the
    autopilot drives back to C0 for the next attempt.
- **Metrics:** CDL-style score (penalty points: pull-ups, encroachments, plus final position),
  attempt time, number of pull-ups, encroachments, rescues, and final lateral and heading error in
  the box. Pre- and post-tests are unassisted, start at C0 and use this score.
- **Reset mechanism:** ATS quickload is not used by default (it stops at a menu the plugin cannot
  pass; 32 s measured). Resets are drive-backs by the autopilot through the input plugin.
- **Coach action:** a single blending weight λ ∈ [0,1] on **steering only**. The coach is
  expected to help most during recoveries. The human always
  controls speed (idle creep, gear R/D). This mirrors the paper, where the human controlled
  roll and yaw and the expert controlled the rest.

## Architecture
```
Wheel ─(SDL2, read directly)─► ATS native plugin (C++ or Rust, SCS SDK 1.16)
                                 ├─ telemetry out (truck+trailer pose, inputs, speed, gear)
                                 └─ input in (virtual steering device, Input SDK)  [Phase 8]
                                        ▲ ▼  ZeroMQ / TCP (JSON or msgpack)
Python orchestrator ─ scenario manager · checkpoint scorer · logger · expert · coach
                                        ▲
scenario spec (YAML, world coords) ──► ATS map mod + checkpoint saves
                                    └─► lightweight sim (PyTorch, vectorized) ─► RL training
```

## Repo layout (target)
```
plugin/            ATS SDK plugin (telemetry + later input device)
ats_bridge/        Python client for the plugin stream; logger; save-loader automation
scenarios/         YAML specs (alley_dock_v1.yaml) + map-mod sources + checkpoint saves
lofisim/           vectorized tractor-trailer sim, scenario compiler, renderer for debugging
calibration/       sysID: replay ATS logs through lofisim, fit parameters, report
rl/expert/         expert policy training (PPO)
rl/learner/        learner model: Boltzmann noise on expert + hybrid PFA skill dynamics
rl/coach/          L2C coach training (PPO, reward = Δskill)
deploy/            live coaching loop in ATS: belief update, blending, reset loop, cues
study/             protocols, consent, analysis notebooks
data/              raw logs (Parquet), never committed; see data/README
```

## Conventions
- **Units:** SI everywhere (m, s, rad, m/s). Convert at the plugin boundary.
- **Coordinates:** SCS world space is Y-up. The yard is flat, so project to the 2D x–z plane.
  Store heading as yaw (rad). Hitch angle = trailer yaw − tractor yaw, wrapped to (−π, π].
- **Logging:** every ATS session writes one Parquet file per attempt, logged at 60 Hz or at the
  game frame rate if lower. Columns are game time, tractor and trailer pose, velocities, raw
  inputs, effective steering, gear, checkpoint events and failure events. Record the game
  version and plugin version in the file metadata.
- **Scenario spec is the source of truth:** the ATS map, the checkpoint saves and the lofisim
  yard are all derived from `scenarios/*.yaml`. Never hand-edit geometry in only one place.
- **Python:** 3.11, uv, ruff, pytest. RL: PyTorch + rsl_rl or CleanRL PPO.
- **Platforms:** the plugin and logging can be built and run on macOS. A plugin loaded by ATS
  under Rosetta must be built **x86_64**. The map editor, the full study rig and RL training run
  on a **Windows PC with an NVIDIA GPU**.

---

## Phase 0 — Setup
- [ ] Buy the ATS base game on Steam (no DLC needed).
- [ ] Hardware: Windows PC with an NVIDIA RTX GPU, and a force-feedback wheel with pedals
      (Logitech G29/G923 class).
- [ ] Download the SCS SDK 1.16 (`https://download.eurotrucksimulator2.com/scs_sdk_1_16.zip`).
      Read the included docs and the headers for channel and config names.
- [ ] Email SCS Software about research or commercial use of ATS in a training study.
- [ ] Complete Driving Academy "Truck Driving Basics" yourself, to learn what the game already
      teaches.

## Phase 1 — Telemetry exploration (can start on the Mac)
**Goal:** know exactly what state we can read, at what rate and precision, before designing
anything else.
- [ ] Build a minimal SDK telemetry plugin that subscribes to every channel and config event
      and streams them over ZeroMQ. Use one of the SDK examples as the template; on macOS
      build a `.dylib` (x86_64) and on Windows a `.dll`.
- [ ] Python `ats_bridge` client: receive the stream, print it live, write Parquet.
- [ ] Confirm these are available, and record the exact names from the SDK headers:
  - tractor world placement (position + orientation), local linear and angular velocity, speed
  - trailer world placement for trailer 0, plus connected/attached state
  - user steering/throttle/brake input **and** effective (post-filter) steering
  - gear (including reverse), engine RPM, parking brake
  - wheel steering angles, and wheel positions from the config events
  - **config geometry:** truck hook position, trailer hook position, wheel positions and
    wheelbases. These seed the lofisim parameters.
- [ ] Measure the effective update rate, latency and noise. Check what happens to the stream
      while paused, in menus and while loading a save.
- [ ] Test drive in any base-game depot with docks: record 10 backing attempts and plot
      tractor and trailer paths plus hitch angle over time.
- [ ] Check the **input-mapping** relationship: steering wheel angle → `input.steering` →
      `effective.steering` → road-wheel angle. Note any smoothing or speed-dependent steering
      settings, and turn off steering assists in game options.
- **Exit criteria:** a written channel table (name, unit, rate, notes) in
  `plugin/CHANNELS.md`, and plots of 10 real attempts. If trailer pose or hitch geometry turns
  out to be unavailable, stop and re-plan.

## Phase 2 — Build the alley-dock map (Windows)
- [ ] Write `scenarios/alley_dock_v1.yaml`: yard bounds, dock box (width, depth, position,
      orientation), cone positions, start pose, checkpoint regions, failure limits.
- [ ] Enable the map editor: in Steam launch options add `-edit` (and `-noworkshop`), run
      windowed, empty the `mod` folder while editing.
- [ ] Create a **new standalone map** with a flat area large enough for the yard, plus a short
      access road so the game has a valid spawn and road graph. Place a flat surface, painted
      markings or cone models for the boundary and dock box, and a spawn point at the start
      pose.
- [ ] Package it as `.scs` (an uncompressed zip) in the mod folder, launch the game with the mod
      and drive the yard.
- [ ] Use telemetry to read back the **actual world coordinates** of the box corners and cones
      (drive to each one) and update the YAML. Telemetry coordinates are authoritative.
- [ ] Get a tractor + trailer in place: either attach a trailer through the in-game job or
      trailer flow, or prepare a save with the trailer attached. Document the method.
- [ ] Create saves at C0, C1, C2, C3 and name them `alley_dock_v1_C{n}`.
- [ ] Find the fastest reliable way to reload a given save (menu automation vs. quickload).
      Measure reset time.
- **Exit criteria:** you can drive the full exercise; every checkpoint save loads with the
  trailer attached and in the right pose; YAML and in-game geometry agree within 0.1 m.

## Phase 3 — Scenario runtime and baseline data
- [ ] Python scorer: detect checkpoint crossings, penalty events (encroachment via geometry,
      jackknife warning, pull-ups), rescues, hard stops, time limit, CDL-style score and final error.
- [ ] Reset loop: on a rescue, the autopilot drives back to the previous checkpoint pose; between
      attempts it drives back to C0.
- [ ] Session runner: N attempts per participant, consent screen, logging of everything.
- [ ] **Pilot study (no coaching):** 5–10 novices × ~20 attempts, plus 2–3 experienced drivers.
      This data is used for (a) calibration, (b) fitting the per-checkpoint skill likelihood,
      (c) validating the learner model (the paper validated on 118 laps).
- **Exit criteria:** the scorer agrees with manual review on 95% of attempts, and the pilot
  dataset is stored with a data card.

## Phase 4 — Lightweight simulator + calibration
- [ ] `lofisim`: batched (B ≥ 4096) kinematic tractor-semitrailer model on GPU.
  - State: x, z, tractor yaw ψ₁, hitch angle φ, speed v, steering δ.
  - Params: tractor wheelbase L₁, hitch offset from rear axle, trailer length L₂ (kingpin to
    trailer axle group), steering ratio and rate limit, max steer, speed response.
  - Speed: the human's idle-creep behaviour is modelled as a speed profile from pilot data; the
    sim does not model the engine or gearbox.
- [ ] Compile the YAML scenario into lofisim geometry: boundary polygon, cones, box,
      checkpoint regions.
- [ ] Debug renderer (top-down matplotlib or pygame). Optional keyboard or wheel play mode.
- [ ] Calibration: replay logged ATS inputs open-loop (and with short-horizon resets) through
      lofisim; fit parameters by least squares on tractor and trailer pose error; report
      position RMSE and hitch-angle RMSE.
- **Exit criteria:** over 5 s replay windows, position RMSE < 0.3 m and hitch RMSE < 3° on
  held-out attempts. Record the fitted parameter ranges; they become the domain
  randomization bounds.

## Phase 5 — Expert policy
- [ ] PPO expert in lofisim: observes tractor pose relative to the box, hitch angle, speed and
      steering; outputs a steering command. Speed follows the human-like creep profile.
- [ ] Reward: progress through checkpoints, success bonus, failure penalty, plus smoothness and
      "human-legible" shaping (few pull-ups, no steering oscillation). The paper shaped its
      expert to be easy to imitate, not just optimal.
- [ ] Domain-randomize the calibrated parameters and the start pose.
- [ ] **Transfer check:** run the expert in ATS through the input device (needs Phase 8 spike).
- **Exit criteria:** ≥ 95% success in lofisim, ≥ 80% in ATS, no jackknifes.

## Phase 6 — Learner model
- [ ] Learner action = expert action + skill-dependent noise and bias (Boltzmann-style; lower
      skill θ ∈ [0,1] → noisier, plus a systematic "steers the wrong way" error at low θ, which
      is the classic backing mistake).
- [ ] Hybrid PFA for skill evolution: up-skill and down-skill probabilities are sigmoids of θ,
      driven by success or failure per segment; randomize the sigmoid parameters per episode.
- [ ] Fit and validate against the pilot data (checkpoint-level skill prediction RMSE), as the
      paper did.

## Phase 7 — Coach (L2C) training
- [ ] Coach observation: scenario state + θ (in training); action: λ for steering; executed
      steering = λ·expert + (1−λ)·learner.
- [ ] Reward: surrogate Δθ from the PFA, as in the paper; PPO with entropy for exploration.
- [ ] Baselines: rule-based fading of λ (RBF) and minimally-invasive assistance (MIA).
- [ ] Deployment belief: a Gaussian likelihood per checkpoint, fitted from pilot data, gives a
      recursive belief over θ.

## Phase 8 — Shared control in ATS (**do a spike of this during Phase 1–2**)
- [ ] Unbind the physical wheel in ATS; register an Input SDK device that provides the steering
      axis (and pass-through throttle, brake and gear if needed).
- [ ] Read the physical wheel directly (SDL2); blend in the plugin at frame rate with the
      expert command and λ received from Python.
- [ ] Force feedback: the game probably won't send it to an unbound wheel. Generate it
      ourselves (self-centering plus a nudge toward the blended steering).
- [ ] Measure end-to-end latency from wheel to road wheels (target < 50 ms).
- **Spike exit criteria:** a constant scripted steering signal and a 50/50 blend both feel
  smooth and drive the truck correctly. If not, re-evaluate ATS versus BeamNG.tech.

## Phase 9 — Deployment + human study
- [ ] Live loop: belief update at each checkpoint, coach outputs λ, blended steering, failure
      reset to the previous checkpoint, fixed-rule audio and visual cues.
- [ ] Study design mirrors the paper: unassisted pre-test (2 attempts) → coached block
      (~15 attempts, ~40 min) → unassisted post-test (2 attempts); 3 arms (L2C, RBF, MIA).
- [ ] Primary outcomes: post-test minus pre-test attempt time, failures, pull-ups, final error.

---

## Key risks (check early)
1. **Steering injection via the Input SDK** may not be smooth, analog and low-latency enough.
   → Phase 8 spike during Phases 1–2.
2. **Trailer pose or hitch geometry** might be missing or unreliable in telemetry. → Phase 1.
3. **Reset speed:** save loading may take many seconds. → Measure in Phase 2; acceptable if
   under ~10 s.
4. **Sim-to-ATS gap** in steering response (filtering, speed-sensitive steering). → Turn off
   assists; calibrate on effective steering.
5. **Licensing** for a study or product built on ATS. → Ask SCS in Phase 0.
6. **Map-editor learning curve.** Fallback: use an existing base-game depot with a dock as the
   v0 scenario.

## References
- CDL alley-dock scoring: pull-ups and encroachments are penalty points (state CDL manuals; check
  the current FMCSA/AAMVA test model before fixing point values).
- Wang et al., *AI Coaching for Accelerating Human Skill Development with RL*, CoRL 2026
  (arXiv 2606.25337). Project page: https://ai-coaching-drone-racing.github.io/
- SCS Telemetry/Input SDK: https://modding.scssoft.com/wiki/Documentation/Engine/SDK/Telemetry
- Map editor launch: https://modding.scssoft.com/wiki/Tutorials/Map_Editor/Launching_the_Map_Editor
- Beginner mapping guide: https://rootlessagrarian.github.io/SCS_ModdingGuide
- Community plugins for reference: RenCloud/scs-sdk-plugin (Windows shared memory),
  eddieavd/fffb (macOS force feedback via telemetry plugin)
