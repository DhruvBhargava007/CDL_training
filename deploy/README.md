# deploy: Claude drives ATS

Python side of autonomous and coached driving in ATS. Every command below is run from the repo root and
starts with `uv run --no-sync python -m`. Steering is left-positive in [-1, 1].

| module | what it does |
|---|---|
| `deploy.auto` | **one command**: truck pose -> nearest game slot + obstacles (ats_map) -> scenario -> feasibility -> route -> live map -> expert / coach |
| `deploy.roam` | roaming map (`deploy.auto --roam`): every slot near the truck coloured by feasibility, suggested target, n/p/Enter/Esc to lock one and dock |
| `deploy.input_client` | low-level client of `plugin/input` (v2: steering, pedals, buttons, park) |
| `deploy.ats_driver` | telemetry + input loop: creep-speed controller, gear changes at standstill, safety, quicksave/quickload, latency |
| `deploy.virtual` | anchors `scenarios/alley_dock_v1.yaml` at the parked truck, writes `scenarios/alley_dock_v1_virtual_<stamp>.yaml` |
| `deploy.calibrate` | scripted steps, sweeps and R/F cycles at ~1 m/s, recorded to Parquet (`device = plugin`) |
| `deploy.expert` | exported expert (or `planner`) on the virtual dock, scored; each attempt starts with a route from wherever the truck is |
| `deploy.route_drive` | dock from anywhere: route (lofisim.route hybrid A*) to the set-up pose, tracked through the driver; replans; rescue drive-backs |
| `deploy.reposition` | old drive-back (forward / reverse legs to C0 or a checkpoint pose); only with `--driveback legacy` |
| `deploy.coach` | blends a human (simulated learner or keys) with the expert through `deploy.blend` |
| `deploy.status`, `deploy.stop` | read-only state; emergency stop from any terminal |
| `deploy.fake_ats` | in-process fake ATS (lofisim plant). Every runner takes `--sim` for a dry run |
| `deploy.fake_server` | stand-alone fake ATS on TCP: both plugins' protocols, so every tool runs unchanged without the game |
| `deploy.blend` | rate-limited blend; on a gear change the old command is dropped and the output fades (never steps) |

## One command (`deploy.auto`)
```bash
uv run --no-sync python -m deploy.auto [--lesson training_course] [--slot N | --list] [--run expert|coach --yard-confirmed] [-- runner flags]
```
| step | what happens | automatic? |
|---|---|---|
| pose | one telemetry frame (read-only, through the hub if it runs); `--at X,Z[,YAW_DEG]` offline | yes |
| pickup | `ats_map.extract` within `--radius` (120 m): slots, obstacles, paved areas from the game files (~0.5 s). Slots nearest first; the first passing the quick checks (shape, collision-free set-up, nothing inside the box) is taken | yes (`--slot N` to force; academy needs `--lesson`, telemetry does not say which map is loaded) |
| scenario | `scenarios/<base>_auto_<stamp>.yaml` via `ats_map.scenario.build_spec`; game obstacles in `obstacles_world` with `kind` (building, cone, fence, trailer, pole, prop; `ats_map.kinds`) and `label`; ats_map preview PNG; summary of slot size / heading, obstacles by kind, yard size | yes |
| shape check | `deploy.bay.transfer_check` box width / depth / side and rig against the expert (a `*_v3*` slot-shape expert: `lofisim.slots.LayoutDist` ranges). Refuses with the reasons and points at `expert_v3.ts` | yes (`--force` to go on) |
| set-up check | `lofisim.sweeps`: box-frame sweep library for this slot shape (cached, built on demand ~30 s on 16 cores; 497 candidates x 8 dockings), mapped into the scenario; drops candidates whose sweep leaves the yard or passes within `--sweep-margin` (0.5 m) of an obstacle (the slot lane itself and the dock face behind it are not checked) | yes |
| route | from the truck's pose: candidates within 7 m / 12 deg of the trained set-up first (they transfer best), then all, by `lofisim.route.plan_docking` (with obstacles) or the route planner. A chosen set-up other than the trained start becomes the scenario's `start` (recorded under `handoff`, `trained_start` kept) | yes |
| map | `ats_bridge.livemap` in its own process (it starts the hub; the runner shares it); `data/deploy/auto/<scenario>_plan.png` is the same picture headless | yes (`--no-map` off) |
| run | `deploy.expert` / `deploy.coach` in-process with `--scenario`, `--expert` and the flags after `--` | only with `--run` and `--yard-confirmed` |

Example (fake game at a synthetic standard slot with two parked trailers, a wall, a fence, a pole, a cone):
```
truck: world (1520.00, -790.00), yaw 40.0 deg, hitch 0.0 deg (telemetry)
obstacles: 8 (3 trailer, 1 building, 1 pole, 1 cone, 1 fence, 1 prop)
check: slot shape inside the training range of expert_v2.ts
sweep library: cached data/route/lib/sweeps_box_9d8405e51460.pt (built in 30.7 s ...)
set-up poses: 206 of 497 candidates dock reliably in simulation (>= 95%), 130 keep the sweep inside the yard, 67 also clear the obstacles by 0.5 m
route: ok, 83.0 m in 1 legs [[1, 83.0]] to set-up candidate 344 (sim success 1.00, sweep clearance 4.05 m), planned in 26.9 s
attempt 1: success 245.3 s (set-up 175.6 s, 1 route plan(s)), 0 pull-ups, score 0.17, 0 encroachments, 0 rescues
```
Real map slots with the current experts (v1/v2): the Council Bluffs warehouse docks (3.7 x 18 m) pass the shape
check but are refused for the yard (the paved lot leaves ~5 m in front of the set-up line; the expert's sweep
needs ~20 m); the Factory Frenzy academy marker (7.5 x 29 m, mirrored side) is refused for its shape. Both are
what the slot-shape expert is for. Still manual: choosing `--lesson` for academy sessions, confirming the yard is
clear (`--yard-confirmed`), and checking in the game that the map's obstacles are complete (painted lines and
prefab-embedded building meshes are not in the data, see `ats_map`). Exit codes: 0 ok, 2 not confirmed, 3 refused.

The live map (also in the fake-game setup) shows the TARGET slot bold (filled, red outline, labelled with its
index and kind), the other slots ats_map found faintly with their index, the set-up pose as a dashed green ghost
rig, obstacles coloured by kind with a legend, the planned route and the rig. `ats_bridge.livemap --scenario <yaml>
--png out.png` renders the same picture headless (rig from one telemetry frame).

### Drivable region: from the road into the lot
`deploy.auto` and `deploy.roam` give the scenario a yard that is the **drivable region** around the slot, not
only the depot's paved lot (`ats_map.drivable`): road items as centre lines with their look's width (template
looks "us 1-1 ..." = 4 m per lane + 1 m shoulders), junction prefabs as node-to-node corridors, the prefab road /
light map polygons and the slots, rasterised at 1 m over the query disc (+70 m), the component holding the slot
(holes filled; obstacles stay obstacles), outlined into one concave polygon (~50-150 corners). The scorer's yard,
encroachment and hard-stop checks and the runners' geofence use the same polygon. `--lot-only` restores the old
lot-only yard.

Routes in such a yard (`deploy.road_route`, used by `deploy.route_drive.plan_route` for every runner and by
`deploy.auto`'s check, for starts >= 60 m from the set-up pose): a Dijkstra corridor on the yard grid (keeps to the
middle of the road, 2.2 m clear of edges and obstacles), smoothed into forward rows, then lofisim's planner only
for the last 35 m into the lot. A truck facing away drives forward to the nearest place with 16 m of clearance (a
wide junction or a lot), turns there with the planner, then follows the corridor. Measured on the Council Bluffs
food factory from the main road: 370 m planned in ~2-5 s (the plain hybrid A* needed 82 s); facing away 785 m in
7.5 s. Every two-stage route is then driven in the kinematic model with the route tracker (the trailer's real
off-tracking) and each simulated tractor + trailer footprint (grown 0.2 m) is checked against the yard polygon, box
lines, cones and obstacles; a stretch that fails (or runs > 1.2 m off a forward leg) is replanned by the planner
from 15 m before to the first clear pose 20 m after (wider on retries) and spliced in (both routes above: 0 repairs,
2305 / 4917 poses checked). Divided roads (road look `road_offset` >= 1 m, 66 looks) have their median added as
thin obstacles (kind fence, label "road median"). The route phase's time limit is per plan and scales with its
length: 2 x length / 0.8 m/s + 120 s (`RouteDriveConfig.time_factor`, `time_margin`; `timeout` is now an
optional hard cap): 220 s for 40 m, 1045 s for 370 m, 2083 s for 785 m.

### Set-up choice, soft markers, tolerance, recover-first rescues (2026-12-01)
- **Fitted set-up (slot-shape expert v3):** before the sweep library, `deploy.auto` runs
  `rl.expert.eval_slots.choose_setup` (lofisim.slots.setup_pose over (R, lead-in), `--fit-per` 64 sims each in
  this layout) and, if the best pose reaches `--fit-success` (0.8), routes to it (`deploy.route_drive.plan_route`,
  two-stage when far). Otherwise (or `--no-fit`) the sweep library decides as before. When none of ats_map's start
  variants is clear, the scenario start becomes `lofisim.slots.fit_setup_pose` (first clear (R, lead-in)).
  While roaming / choosing the nearest slot, a layout-observing expert's per-layout library is not built (only
  cached ones are used; such slots show "fit" and are checked on lock).
- **Soft course markers:** cones and kerbs (sidewalk curves) are written to `soft_obstacles_world`: the scorer and
  the live map count / draw them (contact = encroachment penalty, as the CDL test scores it), lofisim (planner,
  sweeps, env) ignores them. Hard: buildings, walls / fences / barriers, trailers / containers, poles, props, road
  medians. `--hard-cones` restores the old behaviour.
- **Yard tolerance:** a set-up candidate's swept cells may lie up to `--yard-tol` (1.0 m) outside the drivable
  outline (it is a 1 m raster contour).
- **Academy lessons** (`--lesson`) keep ats_map's course yard (lesson triggers do not outline the practice ground).
- **Rescue drive-back in a tight yard:** if no route back to the set-up exists, `deploy.route_drive.pull_forward`
  pulls straight ahead (out along the box centre line) as far as the yard and obstacles allow and hands back to the
  expert (recover first) instead of aborting.

### Roaming (`deploy.roam`, = `deploy.auto --roam`)
```bash
uv run --no-sync python -m deploy.roam [--lesson training_course] [--run expert|coach --yard-confirmed] [-- runner flags]
uv run --no-sync python -m deploy.roam --headless --frames data/deploy/roam      # no window: PNG frames
```
Read-only telemetry (through the hub, which a runner then shares). The window is in world coordinates (north up)
and follows the truck. When the truck is more than `--move` (25 m) from the last query centre and at least
`--min-interval` (3 s) after the last query, a background thread re-runs the ats_map pickup (`--radius` 120 m;
the Extractor caches sectors, so a repeat query takes ~0.4 s) and the cheap feasibility of every slot: shape check
plus the cached sweep library (no route planning). Slots: **green** = fits the expert and has a clear set-up pose in
its yard, **amber** = shape fits but no clear set-up pose (tight yard, obstacles, no collision-free set-up),
**grey** = outside the expert's range. The nearest green slot is the suggested TARGET, with distance and bearing
from the truck. Keys (also typed in the terminal): n / p select, Enter (or l) lock, Esc (or u) unlock, r re-query,
q quit, a number selects that slot; `--target nearest|N` locks automatically. Locking runs `deploy.auto --slot N
--centre <query centre>` in a subprocess (same extraction, so the index is the same slot): it writes the scenario,
checks it and plans the route from where the truck is; the map shows the set-up ghost rig and the route. With
`--run ... --yard-confirmed` the runner starts there; when `deploy.auto` exits (attempt over, or refused) the
map unlocks and roams again. Esc during a run sends Ctrl-C to the runner (brake, park, disarm). A green slot can
be refused at lock time only if the truck is not on a road / paved area connected to that slot (see "Drivable
region" above); roaming then shows the note.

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
  and the segment is retried (dock from anywhere: back to the set-up pose); the attempt ends on success, timeout or a hard stop (`hard_stop.yard_margin` outside
  the yard). Results carry `penalties`, `rescues`, `score` (CDL-style points) and `repositions`.
  `--rules terminate` restores the old behaviour (a failure ends the segment).
- `--reset drive` (default): every attempt starts with a route from wherever the truck is to the set-up pose (see
  "Dock from anywhere" below), and rescues drive the route back to the set-up pose; if no route works the runner
  aborts with "route to ... failed". `--reset quickload` (old `start`) quickloads C0 at each attempt; `--reset checkpoint`
  quicksaves and quickloads checkpoints. Quickload stops at a game menu (32 s measured), so it is opt-in.
- Drive-back rows are logged with phase `reposition` and the old segment number; the scorer ignores them.

## Dock from anywhere (2026-11-30)
Nobody has to move the truck to a start position first. Every attempt starts wherever the truck stands:
- **Route phase** (phase `route`, `cmd.route = 1`): plan a route (`lofisim.route`, wrapped by `deploy.route_drive`:
  15 s wall-clock cap per try, fallbacks to a coarser grid and to smaller collision margins, e.g. for a start
  inside the box) from the current pose to the set-up pose (the spec's `start`, where the expert was trained),
  while the truck stands braked. The tracker drives it at <= 0.8 m/s (0.4 m/s near a cusp). Replan (stopped
  first) when more than 1.5 m off the path, when a leg stalls or the hitch folds past 1.0 rad in reverse, or when
  it arrives outside 1.5 m / 7 deg / 11 deg hitch of the set-up pose (twice at most). Up to 8 plans; each plan may take
  2 x its length / 0.8 m/s + 120 s of driving (`route_drive.time_limit`).
  `deploy.expert`: tracker steering only. `deploy.coach`: the learner is blended with the tracker's steering
  (the tracker is the "expert" until the handoff); with `--direction keys` the learner picks the direction, and
  driving against the route's direction triggers a replan from where they stop.
- **Handoff** at the end of the route: the expert policy (or the coach blend) takes over (phase `attempt`).
- **Scoring** (`ats_bridge.scorer` route mode, switched on by the `cmd.route` column): C0 = where the attempt
  began (pose logged in the C0 event), C1 = set-up done (handoff), C2 / C3 unchanged. Route-phase direction
  changes are not pull-ups and only the hard-hitch rescue applies; encroachments and jackknife warnings count.
  The time limit counts from the set-up; results add `setup_s`, `dock_time_s`, `route` (plans, replans, handoff
  error). Older logs without `cmd.route` score as before. Spec `obstacles` count as encroachments (a "cone" failure
  with `--rules terminate`, as in lofisim).
- The expert's observation keeps its training checkpoints (trailer swing, rear in the box) counted from the
  handoff, so it sees what it saw in training.
- `--reset drive` (default) has **no drive-back between attempts**: attempt 2 routes out of the box from where
  attempt 1 ended. Rescues drive the route back to the set-up pose (`--driveback route`, default) and the expert
  docks from there; `--driveback legacy` uses the old `deploy.reposition` to the last checkpoint pose.
- `ats_bridge.livemap` draws the planned route (forward solid blue, reverse dashed orange) and the set-up pose
  from `data/deploy/live_route.json` (env `CDL_ROUTE_FILE`), written by real runs (not `--sim`).
  `deploy.inputs_view` shows "AUTOPILOT · route to set-up" (or "COACHING · route to set-up").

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
    Attempts start with a route from wherever the truck is to the set-up pose (nothing to do at the start). Then try
    `--expert data/models/deploy/expert.ts --attempts 3`. Results go to `data/deploy/expert_<stamp>/`.
14. **Coach, simulated learner.** `uv run --no-sync python -m deploy.coach --scenario scenarios/alley_dock_v1_virtual_<stamp>.yaml --expert data/models/deploy/expert.ts --human sim --theta 0.3 --coach rbf --attempts 3 --yard-confirmed --delay 5`.

## Developing without ATS
`deploy.fake_server` is a separate process that serves the telemetry protocol (`plugin/src/telemetry.cpp`) and
the input protocol (`plugin/input`) over a lofisim world in real time (60 game frames per second, `--speed N` for
N times faster). No tool needs `--sim` or any change: they are pointed at it by environment variables
(`ats_bridge/ports.py`), whose defaults are the real ports, so nothing changes for the game.

| variable | default | used by |
|---|---|---|
| `CDL_PORT_BASE` | unset | sets all below: telemetry = base, input +1, hub +2, display feed +3, fake control +9 |
| `CDL_TELEMETRY_PORT` | 45890 | `ats_bridge.client.stream`, `ats_bridge.hub` (upstream), `deploy.fake_server` |
| `CDL_INPUT_PORT` | 45891 | `deploy.input_client`, `deploy.ats_driver` and every runner |
| `CDL_HUB_PORT` | 45892, or telemetry + 2 | `ats_bridge.hub`, `stream()`, the live map's hub check |
| `CDL_SHARE_PORT` | 45893, or telemetry + 3 | `deploy.share` (runners) and `deploy.inputs_view` |
| `CDL_CONTROL_PORT` | telemetry + 9 | `deploy.fake_server` and its `ctl` command |

An individual variable wins over `CDL_PORT_BASE`. When only `CDL_TELEMETRY_PORT` is set, the hub and display
feed follow it, so a moved telemetry port can never fall back to the game's hub. **While ATS runs, always use
other ports** (e.g. 46890): the fake refuses to start on a port the game holds.

Fully offline coached run (one terminal each, all from the repo root, `export CDL_PORT_BASE=46890` in 2-5):

```bash
# 1. the fake game, placed at a virtual scenario's start (or --pose x,z,yaw_deg[,hitch_deg] in world coords,
#    or --at sx,sz,yaw_deg[,hitch_deg] in the scenario frame to start "anywhere"); --speed 4 for quick runs
uv run --no-sync python -m deploy.fake_server --telemetry-port 46890 --input-port 46891 \
    --scenario-start scenarios/alley_dock_v1_vnl56_virtual_<stamp>.yaml
# 2. live map (starts ats_bridge.hub on 46892 itself)
uv run --no-sync python -m ats_bridge.livemap --scenario scenarios/alley_dock_v1_vnl56_virtual_<stamp>.yaml
# 3. human vs machine steering window (UDP feed on 46893)
uv run --no-sync python -m deploy.inputs_view
# 4. coached run with the simulated learner
uv run --no-sync python -m deploy.coach --scenario scenarios/alley_dock_v1_vnl56_virtual_<stamp>.yaml \
    --expert data/models/deploy/expert_v2.ts --human sim --theta 0.3 --coach data/models/deploy/coach_v3.ts \
    --attempts 2 --yard-confirmed
# 5. anything else: deploy.status, deploy.stop, deploy.expert, deploy.calibrate, deploy.virtual anchor,
#    ats_bridge live / record, study.pilot (without --sim), deploy.input_client ...
uv run --no-sync python -m deploy.fake_server ctl pause       # also: unpause, focus off|on, state,
                                                              # pose x,z,yaw_deg[,hitch_deg], speed N, quit
```
To make a fresh virtual scenario offline, start the fake with `--rig scenarios/alley_dock_v1_vnl56.yaml --pose
1500,-800,30,0` and run `deploy.virtual anchor --scenario scenarios/alley_dock_v1_vnl56.yaml --yard-confirmed
--out <dir>`. `SIGUSR1` / `SIGUSR2` to the server toggle pause / focus too. `tests/test_fake_server.py` runs
status, record through the hub, the plugin protocol, anchor and an expert attempt against it on free ports.

What the fake does like ATS: hello and every config event on connect (model origins away from the axles, so
`rig_params` and `truck_state` do real work; L1, hitch offset and L2 come back exactly from the YAML rig); one
telemetry client at a time; `state` messages and frozen frames while paused; the measured steering (a rate command,
+u steers right, ~0.625/s of effective steering at |u| = 1, 0 holds) and selector (gearup / geardown step
R ← N → D, geardrive / gearreverse do nothing, `truck.engine.gear` 0 when parked); the input plugin's messages,
replies and errors, arm refused while paused / unfocused / releasing, 200 ms watchdogs, fades, slew, pedal cap and
rise rate, button pulses with the 4-deep press queue and `busy`, device deactivation on pause / focus loss /
quickload, fail-safe park and `out` records.

Limits versus the real game: the longitudinal model (idle creep 0.3 m/s, brake strength, acceleration), quickload
timing (1 s gap + 1 s paused) and parking-brake behaviour are `deploy.fake_ats` assumptions; the kinematics are
lofisim's (no tyre slip, no suspension, flat ground, nothing to collide with); steering rate is constant, not
speed dependent; no keyboard or wheel, so the plugin's silence leaves steering where it is; the generic device is
always "bound"; `seen_milli` / `pending_release` are approximations (the fake never loses a release); telemetry
has a reduced channel set (pose, speed, local velocities, gears, inputs, effective inputs, parking brake, wheel
steering, rpm, trailer); with `--speed N` the clients still run at 60 Hz wall clock, so control is N times
coarser in game time (expert and coach runs work up to about `--speed 8`; watchdogs stay on the wall clock).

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
