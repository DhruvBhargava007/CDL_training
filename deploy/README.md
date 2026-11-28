# deploy: Claude drives ATS

Python side of autonomous and coached driving in ATS. Every command below is run from the repo root and
starts with `uv run --no-sync python -m`. Steering is left-positive in [-1, 1].

| module | what it does |
|---|---|
| `deploy.input_client` | low-level client of `plugin/input` (v2: steering, pedals, buttons, park) |
| `deploy.ats_driver` | telemetry + input loop: creep-speed controller, gear changes at standstill, safety, quicksave/quickload, latency |
| `deploy.virtual` | anchors `scenarios/alley_dock_v1.yaml` at the parked truck, writes `scenarios/alley_dock_v1_virtual_<stamp>.yaml` |
| `deploy.calibrate` | scripted steps, sweeps and R/F cycles at ~1 m/s, recorded to Parquet (`device = plugin`) |
| `deploy.expert` | exported expert (or `planner`) on the virtual dock, scored, with drive-back resets |
| `deploy.reposition` | drive-back reset: forward / reverse legs at <= 1 m/s to C0 or a checkpoint pose, planned in lofisim |
| `deploy.coach` | blends a human (simulated learner or keys) with the expert through `deploy.blend` |
| `deploy.status`, `deploy.stop` | read-only state; emergency stop from any terminal |
| `deploy.fake_ats` | in-process fake ATS (lofisim plant). Every runner takes `--sim` for a dry run |
| `deploy.blend` | rate-limited blend; on a gear change the old command is dropped and the output fades (never steps) |

## How it controls the truck
- Pedals: `aforward` = throttle, `abackward` = brake, both capped at `--max-pedal` (default 0.5, also enforced
  in the plugin). This assumes the ATS transmission setting **Automatic**. In **Arcade**, the brake key also
  reverses, so never use Arcade. `--reverse-swap` swaps the pedals while in reverse, in case the game does that.
- Speed: a PI controller holds `--creep` (1 m/s). It brakes when the truck is more than 0.15 m/s too fast, so
  idle creep cannot run away.
- Gear: changes only when the truck has stood still for 0.3 s, with `gearup` / `geardown` pulses (real automatic:
  R <- N -> D, one step per press; `shift_mode="direct"` uses `gearreverse` / `geardrive`). Each step is
  confirmed from `truck.displayed.gear`; an unconfirmed press is repeated after 2 s, up to 5 tries, then an abort.
- Buttons: every press attempt is spaced >= 0.5 s from the previous one. A press refused as `busy` (a pulse still
  held) is retried and never counted as done; a press the game drops is caught by the telemetry confirmation.
  On every session end the driver releases the pedals and disarms, which makes the plugin release all inputs.
- Parking brake: a toggle. It is only pressed after telemetry shows its state, only at a standstill, and re-pressed
  only if `truck.brake.parking` has not changed 1.5 s after an accepted press.
- Expert runs: lofisim's `HumanSpeed` chooses R, F or stop at 10 Hz from the scenario-frame state. The expert gets
  the `rl.export` observation dict and its steering is held between the 10 Hz control steps.
- Scoring: `ats_bridge.scorer` scores every telemetry row in the world frame. It uses the virtual YAML's
  `world_origin`, the rig from the config events, and overhangs and widths from the YAML.

## Rules and resets (recover first, 2026-11-25)
- `--rules recover` (default): pull-ups, encroachments (footprint over the yard or box line, or a cone) and
  jackknife warnings are penalty events; a rescue (too many pull-ups or too long in a segment, or |hitch| >
  `rescue.hard_hitch`) drives the rig back to the pose recorded when the last checkpoint was crossed (straightened)
  and the segment is retried; the attempt ends on success, timeout or a hard stop (`hard_stop.yard_margin` outside
  the yard). Results carry `penalties`, `rescues`, `score` (CDL-style points) and `repositions`.
  `--rules terminate` restores the old behaviour (a failure ends the segment).
- `--reset drive` (default): every attempt starts with a drive-back to C0, and rescues drive back too. Tolerance
  1.0 m and 5 deg on the trailer axle and heading, hitch within 5 deg; up to 8 legs, then the runner aborts with
  "drive-back ... failed". `--reset quickload` (old `start`) quickloads C0 at each attempt; `--reset checkpoint`
  quicksaves and quickloads checkpoints. Quickload stops at a game menu (32 s measured), so it is opt-in.
- Drive-back rows are logged with phase `reposition` and the old segment number; the scorer ignores them.

## Safety
- The truck only moves with `--yard-confirmed`. That flag means you have checked that the area is empty.
- Checks run on every 60 Hz tick: a **geofence** (calibrate: `--radius`, default 30 m; dock: the yard polygon plus
  5 m), a **speed cap** of 2 m/s (+0.3 margin), a **hitch cap** (calibrate 50°; dock: 5° above the rescue's
  hard hitch, 95°, or with `--rules terminate` above the 60° jackknife limit), **game paused**, **telemetry stale** (more than 0.5 s), and **plugin disarmed** (pause,
  menu, focus loss, or `deploy.stop`). Any of these aborts. The abort brakes the truck to a standstill, sets
  the parking brake and disarms. If the session cannot be held (game paused, telemetry stale), the plugin's own
  fail-safe parks the truck at the next standstill instead. Ctrl-C does the same.
- **Emergency stop from a second terminal:** `uv run --no-sync python -m deploy.stop`. It disarms whatever is
  running. The telemetry plugin serves one client at a time, so while a runner holds the telemetry stream, the
  runner itself brakes and parks, and the plugin's fail-safe acts as a backup. With no runner, `stop` brakes
  and parks the truck itself.
- If the truck keeps creeping and nothing stops it, **press the brake key and take over.** The plugin is
  silent for every input it does not claim, so the keyboard always works for those inputs.
- `ats_bridge live` and `record` use the same single telemetry stream. Do not run them while a deploy runner is
  running. `deploy.input_client` does not use telemetry, so it can run beside `ats_bridge live`.

## First in-game test (main session): smallest steps first
Setup: ATS closed. Build and test the plugin (`cmake --build plugin/input/build`,
`uv run --no-sync pytest tests/test_input_plugin.py`), then install it (`plugin/input/install_mac.sh`). Start
ATS windowed beside a Terminal. Options: transmission **Automatic**, steering assists off. Drive to a big, flat,
empty lot with the trailer attached and nothing within 30 m. Engine on, parking brake on, trailer straight.
Keep a second Terminal open with `uv run --no-sync python -m deploy.stop` typed in. If ATS pauses when it loses
focus, add `--delay 5` and click into the game. In the steps below, `D` means `uv run --no-sync python -m deploy.ats_driver`
and `I` means `uv run --no-sync python -m deploy.input_client`.

0. **Dry run, no game:** `D creep --sim --direction forward --yard-confirmed` and
   `uv run --no-sync python -m deploy.expert --scenario scenarios/alley_dock_v1.yaml --sim --yard-confirmed`.
1. **Status (read-only).** `D status`. Expect `plugin.version 0.2.0`, `inputs 21` (1 means the game refused the
   multi-input device), `semantical.polled true` in the cab, `telemetry.ok true`, `truck.parking true`.
   Check `game.log.txt` for `[cdl_input] semantical device (21 inputs): register result 0` and
   `fail-safe telemetry ok`. Steer with the keyboard: it must feel unchanged.
2. **Constant steering, parked.** `D steer --value 0.2 --seconds 3 --delay 5`. Pass: `steer_in` is about +0.2 and the
   wheels turn **left**. If they turn right, add `--invert` to every later command. If there is no change, the
   `steering` mix is not driven: stop here.
3. **Pedal mix, still parked** (parking brake on, so the truck cannot move). In terminal 3 run
   `uv run --no-sync python -m ats_bridge live`, then `I pedal --aforward 0.1 --seconds 2 --delay 5`. Pass:
   `truck.input.throttle` is near 0.1 and the RPM rises. Repeat with `--abackward 0.3`: `truck.input.brake` should
   be near 0.3. Note the scaling, any dead zone, and whether a held brake at a standstill does anything other
   than brake.
4. **Buttons.** `I press parkingbrake --delay 5`: the parking brake goes **off**. Run it again: it goes **on**.
   If one press toggles twice or never, retry with a longer pulse (`--ms 300`). Stop `ats_bridge live` now.
5. **Throttle 0.1 forward for 2 s.** `D creep --direction forward --throttle 0.1 --seconds 2 --yard-confirmed --delay 5`.
   Expect: parking brake released, D engaged, the truck moves slowly, then brakes to a stop and parks.
   Note `top_speed` and whether the truck creeps with zero throttle.
6. **Reverse.** `D creep --direction reverse --throttle 0.1 --seconds 2 --yard-confirmed --delay 5`. Expect R
   to engage only at a standstill (`gear` < 0) and the truck to move backwards. If the throttle does nothing
   in reverse, try `--reverse-swap`.
7. **Closed-loop creep.** `D drive --direction forward --distance 3 --yard-confirmed --delay 5`, then
   `D drive --direction reverse --distance 2 --yard-confirmed --delay 5`. Expect about 1 m/s and a clean stop.
8. **Quicksave / quickload.** `D save --yard-confirmed --delay 5`, then `D drive --direction forward --distance 2 --yard-confirmed`,
   then `D load --yard-confirmed`. Pass: the truck is back at the saved pose (attached, parked). `reset_s` is the
   reset time (target under 10 s), and `evidence` shows how the reload was detected.
9. **Latency** (parked). `D latency --delay 5`. Record `input` (command to `truck.input.steering`) and `effective`
   (to `truck.effective.steering`), with median and p95.
10. **Stop drill.** Start `D drive --direction forward --distance 15 --yard-confirmed --delay 5`, and after 3 s
    run `uv run --no-sync python -m deploy.stop` in terminal 2. Expect a braked stop, the parking brake on,
    and the runner exiting.
11. **Calibration recording.** `uv run --no-sync python -m deploy.calibrate --yard-confirmed --radius 30 --delay 5`.
    Output goes to `data/calibration/plugin_<stamp>/` (`attempt_001.parquet`, `plan.json`). Check it with
    `uv run --no-sync python -m ats_bridge report data/calibration/plugin_*/attempt_001.parquet`.
12. **Virtual dock.** Park where the yard fits: about 75 × 60 m, with the box ~32 m behind-left of the start
    and the trailer straight. Run `uv run --no-sync python -m deploy.virtual anchor --yard-confirmed`. It
    prints the yard corners in world x, z and writes `scenarios/alley_dock_v1_virtual_<stamp>.yaml`.
13. **Expert (planner first).** `uv run --no-sync python -m deploy.expert --scenario scenarios/alley_dock_v1_virtual_<stamp>.yaml --expert planner --yard-confirmed --delay 5`.
    Attempts start with a drive-back to C0 (nothing to do for the first one). Then try
    `--expert data/models/deploy/expert.ts --attempts 3`. Results go to `data/deploy/expert_<stamp>/`.
14. **Coach, simulated learner.** `uv run --no-sync python -m deploy.coach --scenario scenarios/alley_dock_v1_virtual_<stamp>.yaml --expert data/models/deploy/expert.ts --human sim --theta 0.3 --coach rbf --attempts 3 --yard-confirmed --delay 5`.

## Not known until tested in ATS
- Whether the 17-input semantical device registers.
- The range and scaling of `aforward` and `abackward`.
- Whether a bool is taken as an edge or a level (try `repeat` if presses are missed).
- Whether the `pause` and `menu` buttons work while the device is active.
- Idle creep speed, brake strength, and whether the game pauses on focus loss.
- Whether quickload deactivates the device (the driver re-arms either way).
- Telemetry during loading: a gap, paused frames or `timer_restart`. All three are accepted as evidence of a reload.
- The truck's real maximum steering angle (`--max-steer`, CHANNELS.md: 0.698 rad).
- Effective steering is taken as linear in the road-wheel angle for the expert's `steer` observation.
- The trailer's overhangs: the YAML has 53 ft values, and the scorer footprint uses them.

## Notes
- With `--reset checkpoint`, ATS's single quicksave slot no longer holds C0 after a checkpoint. The next attempt
  then asks you to load a named save of the anchored start (`<scenario>_C0`), so make one in the game
  menu right after anchoring. The slot owner is tracked in `data/deploy/quickslot.json`.
- `deploy.coach --human keys` reads the global key state of the arrow keys on macOS (← → steer; with `--direction keys`, ↑ forward, ↓ reverse). Terminal needs Input Monitoring
  permission, and those keys must be unbound in ATS. The game's own keyboard steering cannot be read while the
  plugin owns steering. A wheel (SDL2) is still Phase 8 work.
- The coach `.ts` gets a constant `--theta-estimate`. The recursive belief (`deploy/belief.py`) needs fitted
  pilot likelihoods and is not wired in yet.
