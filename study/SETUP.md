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
   Transmission: Real automatic. Make sure ← and → are not bound in ATS controls.
2. Live map: `uv run python -m ats_bridge.livemap --scenario scenarios/alley_dock_v1_vnl56_virtual_20261126_113924.yaml`
   (starts the telemetry hub; click back into ATS afterwards: the game only takes plugin input while frontmost).
3. Check the rig: `uv run python -m deploy.status`, and compare the truck/trailer ids above. If the spawn moved,
   re-anchor: drive to open ground with ~75 x 60 m free and run
   `uv run python -m deploy.virtual anchor --scenario scenarios/alley_dock_v1_vnl56.yaml --yard-confirmed`
   (then set L1/L2 in the written file to the calibrated values above).
4. Keys (first time on a machine): `uv run python -m deploy.keycheck` must print OK (the app running the
   command needs Input Monitoring permission).
5. Expert demo: `uv run python -m deploy.expert --scenario <virtual yaml> --expert data/models/deploy/expert.ts --attempts 2 --rules recover --reset drive --yard-confirmed`
6. Coached (human steers with ← →, speed/gear/direction by the autopilot, help fades 80% → 40% → 0):
   `uv run python -m deploy.coach --scenario <virtual yaml> --expert data/models/deploy/expert.ts --human keys --keys left,right --coach rbf --attempts 3 --rules recover --reset drive --yard-confirmed`
7. Stop anything: Esc/pause in ATS, or `uv run python -m deploy.stop`.

Logs: `data/deploy/<runner>_<stamp>/` (`attempt_NNN.parquet`, `attempt_NNN_start.parquet` for the drive-back).
