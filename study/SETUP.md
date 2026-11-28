# Session setup in ATS (Mac)

## Where the rig and yard come from
**Driving Academy → second module → lesson "Factory Frenzy"** (ATS 1.62.2.2s, found 2026-11-26).
The lesson spawns its own truck and trailer on an empty practice ground with no traffic, so nobody has to hunt for
jobs, trailers or open lots. Restarting the lesson is also a full reset (e.g. after a jackknife).

Rig the lesson gave us on 2026-11-26 (read from telemetry config events):
- Tractor: Volvo VNL (`vehicle.volvo.vnl2025`), long-wheelbase variant
- Trailer: 53 ft dry van, 2 axles (`scs_box.dry_53_f_no_sideskirts`)
- Calibrated: L1 5.633 m, hitch offset 0.272 m, L2 11.065 m, max steer 0.698 rad
  (held-out RMSE 2.6 cm / 0.03 deg; `data/calibration/vnl56_dry53f_fit.json`)
- Scenario: `scenarios/alley_dock_v1_vnl56.yaml`; anchored virtual dock on the practice ground:
  `scenarios/alley_dock_v1_vnl56_virtual_20261126_113924.yaml` (yard x 1719-1800, z 2316-2406)

**Not yet verified:** that the lesson spawns the same rig at the same pose every time. Check on the next start
(below, step 3). Academy saves are separate from career saves; the lesson cannot be saved mid-way. The lesson may
have its own fail rules (cones, time); note them if they interrupt runs.

## Starting a session
1. Start ATS → Driving Academy → module 2 → **Factory Frenzy**. Windowed or borderless (so the map can sit on top).
   Transmission: Real automatic. Make sure ← → ↑ ↓ are not bound in ATS controls (and Space, if you use it as the
   stop key below; ATS may bind it to the parking brake).
2. Live map: `uv run python -m ats_bridge.livemap --scenario scenarios/alley_dock_v1_vnl56_virtual_20261126_113924.yaml`
   (starts the telemetry hub; click back into ATS afterwards: the game only takes plugin input while frontmost).
3. Check the rig: `uv run python -m deploy.status`, and compare the truck/trailer ids above. If the spawn moved,
   re-anchor: drive to open ground with ~75 x 60 m free and run
   `uv run python -m deploy.virtual anchor --scenario scenarios/alley_dock_v1_vnl56.yaml --yard-confirmed`
   (then set L1/L2 in the written file to the calibrated values above).
4. Keys (first time on a machine): `uv run python -m deploy.keycheck` (checks ← → ↑ ↓; add `--keys
   left,right,up,down,space` if you use the stop key) must print OK (the app running the command needs Input
   Monitoring permission).
5. Expert demo: `uv run python -m deploy.expert --scenario <virtual yaml> --expert data/models/deploy/expert.ts --attempts 2 --rules recover --reset drive --yard-confirmed`
6. Coached (help fades 80% → 40% → 0):
   `uv run python -m deploy.coach --scenario <virtual yaml> --expert data/models/deploy/expert.ts --human keys --keys left,right,up,down --direction keys --stop-key space --coach rbf --attempts 3 --rules recover --reset drive --yard-confirmed`
   - ← → steer (blended with the expert). Hold ↑ = creep forward (a pull-up), hold ↓ = creep in reverse, release
     (or hold both) = brake and hold. Stop before changing direction; the autopilot shifts R ← N → D itself.
   - Speed is a fixed creep (`--creep`, 1 m/s); speed cap, geofence, hitch cap and the watchdog still apply.
   - Rescues and the drive-back to C0 between attempts are autopilot; after one, let go of all keys before
     driving again (held keys are ignored until released). Space = emergency stop (brake + parking brake).
   - Without `--direction keys` (or with `--direction auto`) the autopilot picks the direction, as before;
     then `--keys left,right` is enough.
   - Dry run first without the game: add `--sim` (keys are read, nothing is sent to ATS).
7. Stop anything: Esc/pause in ATS, or `uv run python -m deploy.stop`.

Logs: `data/deploy/<runner>_<stamp>/` (`attempt_NNN.parquet`, `attempt_NNN_start.parquet` for the drive-back).

## Real bay + one-person pilot
Practise on a real painted parking bay (so mirrors work) instead of the virtual dock, then run pre-test → coached →
post-test on yourself and fit the learner model to your data. Nothing here sends input except the deploy.coach
blocks (step 5), which need `--yard-confirmed` as usual. In those blocks you drive (steering and ↑/↓ direction);
the autopilot only rescues and drives back. Use a participant **code** (P001), never a name.

1. **Capture the bay** (~10 min; read-only telemetry, you drive). Pick a bay with open ground in front of it
   (the printed yard, about 75 × 60 m around the bay, must be drivable). Keep the live map off or use the hub.
   `uv run python -m deploy.bay capture --scenario scenarios/alley_dock_v1_vnl56.yaml`
   Back up and stop so the **trailer's rear centre** is on each painted corner: the 2 entrance corners, then the 2
   back corners; press Enter at each (`el`/`er`, `bl`/`br` = use the trailer's rear-left/right corner instead).
   Optional `s`: the current truck pose becomes C0 (otherwise C0 is the training start relative to the box, which
   the autopilot drives to). `w` writes `scenarios/alley_dock_v1_vnl56_bay_<stamp>.yaml` and the log
   `data/bay/bay_<stamp>.parquet`. Check the residual (< 0.3 m per corner) and the printed **VERDICT**:
   "expert should transfer" or "needs retraining for this layout" (start pose, side, bay width/depth and rig vs the
   expert's training distribution). Centre-line alternative: `--mode centreline --width 3.7` and mark the middle
   of the entrance line, then of the back line. Recompute offline any time:
   `uv run python -m deploy.bay from-log data/bay/bay_<stamp>.parquet [--mark 12.5:e --mark 30:b ...]`;
   verdict for any spec: `uv run python -m deploy.bay check scenarios/<spec>.yaml`.
2. **Sim check** (~15 s): does the expert dock in lofisim on this layout?
   `uv run python -m rl.expert.evaluate --scenario scenarios/<bay yaml> --expert data/models/deploy/expert.ts --n 256`
   (uses the spec's calibrated rig; look at `success`, `pullups_mean`, `rescues_mean`; the training layout gives
   ~0.85-0.9 success at this n).
3. **Live map** (optional): `uv run python -m ats_bridge.livemap --scenario scenarios/<bay yaml>`.
4. **Dry run** (~1 min): `uv run python -m study.pilot --participant P001 --scenario scenarios/<bay yaml> --sim --pre 1 --coached 1 --post 1`
   (simulated learner, scripted direction). Add `--direction keys` to practise the ↑/↓ lever against the fake
   ATS (the keyboard is read, nothing is sent to the game; the terminal needs Input Monitoring permission).
5. **Pilot session** (~1.5-2 h at 3-5 min per attempt incl. the drive-back; pre 2 ≈ 10 min, coached 15 ≈ 60 min,
   post 2 ≈ 10 min):
   `uv run python -m study.pilot --participant P001 --scenario scenarios/<bay yaml> --expert data/models/deploy/expert.ts --pre 2 --coached 15 --post 2 --coach rbf --no-consent --yard-confirmed --rules recover --reset drive --stop-key space`
   Defaults: `--human keys --direction keys --keys left,right,up,down` for every block. You steer with ← → and
   choose the direction yourself: hold ↑ = creep forward (pull-up), hold ↓ = creep in reverse, neither = brake
   and hold. The autopilot only holds the creep speed, shifts at a standstill, and does rescues and the drive-back
   to C0 between attempts (keys are ignored until released after those). `--stop-key space` = emergency stop
   (unbind Space in ATS); Esc/pause also aborts. Unbind the four arrow keys in ATS. pre/post: λ = 0 (the expert is
   only logged); coached: rbf fade 0.8 → 0, or `--coach mia`, `--coach data/models/deploy/coach.ts`, `--coach 0.5`.
   `--direction auto` hands the direction back to the scripted rule. Press Enter before each block, then click back
   into ATS. Unknown options (e.g. `--stop-key`) are passed to every deploy.coach call.
   Output: `data/sessions/P001/pilot_<stamp>/manifest.json` (+ `<block>/coach_<stamp>/attempt_NNN.*`). If a block
   aborts, continue with `--resume data/sessions/P001/pilot_<stamp>` (finished blocks are skipped). Drop
   `--no-consent` (and pass `--consent-file`) for anyone but yourself.
6. **Fit the learner model** (~10-60 s): `uv run python -m rl.learner.fit data/sessions/P001/pilot_<stamp>/manifest.json`
   → `learner_fit.json` next to the manifest: per direction (rev/fwd) noise sigma, correlation time, wrong-way
   fraction and their wrong-way persistence, as `effective` values and as `noise_params` (NoiseParams fields), per
   block too; per-checkpoint segment stats (reached / clean / rescues / passage time). Your skill is unknown, so by
   default the values are taken as the theta = 0 (novice) values; `--theta 0.4` or
   `--theta-by-block pre=0.2,coached=0.4,post=0.6` changes that. `expert_replay_vs_logged` should be ~0.
