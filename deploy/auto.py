"""One command from "the truck is here" to "the expert (or coach) backs into the nearest real slot".

    uv run --no-sync python -m deploy.auto                                   # pick up, check, plan; live map
    uv run --no-sync python -m deploy.auto --run expert --yard-confirmed     # ... and dock with the expert
    uv run --no-sync python -m deploy.auto --run coach --yard-confirmed -- --human sim --theta 0.3 \\
        --coach data/models/deploy/coach_v3.ts                               # coached (flags after -- go to the runner)
    uv run --no-sync python -m deploy.auto --at 2190,-13880,90 --no-map      # offline: world x, z[, yaw deg]
    uv run --no-sync python -m deploy.auto --lesson training_course          # Driving Academy (its own map)
    uv run --no-sync python -m deploy.auto --scenario scenarios/<any>.yaml   # skip the pickup, check + run a spec
    uv run --no-sync python -m deploy.auto --roam [--run expert --yard-confirmed]   # roaming map (deploy.roam)

Pipeline (each step prints one or two lines; any refusal stops before the truck moves, exit code 3):
 1. pose      the truck's pose from one telemetry frame (read-only; through the hub if it runs), or --at.
 2. pickup    ats_map: slots, static obstacles and paved areas within --radius of the truck, read from the installed
              game files. Slots are tried nearest first; the first one that passes the quick checks (slot shape
              within the expert's range, a collision-free set-up pose, no obstacle inside the box) is taken
              (--slot N forces one, --list prints them). --map / --lesson as ats_map.scenario.
 3. scenario  scenarios/<base>_auto_<stamp>.yaml (ats_map.scenario.build_spec: box = the slot, world_origin, yard
              clipped to the lot, the game obstacles in `obstacles_world` with their kind), the ats_map preview PNG
              next to it, and a summary: slot size / orientation, obstacles by kind, yard size.
 4. check     a) slot shape vs the expert (deploy.bay.transfer_check: box width / depth, rig; a slot-shape expert,
              contract expert_v3, uses lofisim.slots.LayoutDist instead). b) set-up poses: the box-frame sweep library
              (lofisim.sweeps, cached per slot geometry, built on demand on all cores, ~30 s) gives the candidate
              handoff poses the expert docks from in simulation; those whose sweep leaves the yard or comes within
              --sweep-margin of a game obstacle are dropped. c) a route from the truck's pose to the best clear
              set-up pose (lofisim.route.plan_docking). If the chosen set-up is not the spec's trained start it
              becomes the scenario's `start` (the runners route there, then hand off), recorded under `handoff`.
 5. map       ats_bridge.livemap with the scenario: slot, obstacles by kind, yard, route, rig (--no-map: off).
 6. run       with --run expert|coach and --yard-confirmed: deploy.expert / deploy.coach on the scenario with
              --expert (default: the newest of data/models/deploy/expert_v3_1.ts, expert_v3.ts, expert_v2.ts, expert.ts; v3 takes the
              32-key slot-shape observation that deploy.dock appends, see default_expert) and any
              flags after `--`. Without --yard-confirmed nothing moves, as everywhere.

Everything is offline-testable against deploy.fake_server (CDL_PORT_BASE=46890 etc.). Writes data/deploy/auto/
<scenario>.json (the decisions and timings) and <scenario>_plan.png (scenario frame: slot, obstacles, route).
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "data/models/deploy"
EXPERTS = ("expert_v3_1.ts", "expert_v3.ts", "expert_v2.ts", "expert.ts")  # newest first; each is checked by content
SLOT_SHAPE_EXPERT = "expert_v3_1.ts"
BASE = ROOT / "scenarios/alley_dock_v1_vnl56.yaml"
OUT = ROOT / "data/deploy/auto"
REFUSED = 3


class Refusal(RuntimeError):
    pass


DEPLOY_OBS = 25  # deploy.dock feeds rl.export.EXPERT_KEYS (21 DockEnv columns + 4 rig parameters)
SLOT_OBS = 32    # contract expert_v3: + lofisim.multi.LAYOUT_OBS, appended by deploy.dock (DockObs.layout_obs)
DEPLOYABLE = (DEPLOY_OBS, SLOT_OBS)


def expert_contract(path):
    """spec.json of an exported expert (keys, contract, meta), or {} (planner, .pt, unreadable)."""
    if path in (None, "planner") or not str(path).endswith(".ts"):
        return {}
    import json

    import torch
    try:
        extra = {"spec.json": ""}
        torch.jit.load(str(path), map_location="cpu", _extra_files=extra)
        return json.loads(extra["spec.json"])
    except Exception:  # noqa: BLE001 - unreadable: no contract
        return {}


def expert_input_dim(path):
    """Observation width an exported expert accepts (probed with zeros), or None if it cannot be loaded."""
    if path in (None, "planner"):
        return DEPLOY_OBS
    import warnings

    import torch
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = torch.jit.load(str(path), map_location="cpu")
    except Exception:  # noqa: BLE001 - not a TorchScript file (a .pt checkpoint): assume the deploy contract
        return DEPLOY_OBS
    for d in (DEPLOY_OBS, 32, 21):
        try:
            with torch.no_grad():
                m(torch.zeros(1, d))
            return d
        except Exception:  # noqa: BLE001, S112 - wrong width, try the next
            continue
    return None


def default_expert(show=None):
    """The newest exported expert the deploy runners can feed: expert_v3 (slot-shape, 32 keys = the 25-key contract
    + lofisim.multi.LAYOUT_OBS, which deploy.dock appends), else expert_v2 / expert (25 keys)."""
    for name in EXPERTS:
        p = MODELS / name
        if p.exists():
            if expert_input_dim(p) in DEPLOYABLE:
                return p
            if show:
                show(f"note: {name} takes a {expert_input_dim(p)}-key observation the deploy runners do not feed; "
                     "using an older expert")
    return MODELS / EXPERTS[-1]


def is_slot_shape_expert(expert):
    """Slot-shape expert: its export declares contract expert_v3 / the layout keys (else, for checkpoints, the
    file name *_v3* / *slots*)."""
    c = expert_contract(expert)
    if c:
        from lofisim.multi import LAYOUT_OBS
        return c.get("contract") == "expert_v3" or any(k in LAYOUT_OBS for k in c.get("keys", ()))
    n = Path(str(expert)).name
    return "_v3" in n or "slots" in n


# ---- 1. pose ------------------------------------------------------------------------------------------------
def telemetry_pose(timeout=5.0):
    """World pose dict (x, z, yaw, hitch, steer) of the tractor rear axle from telemetry (read-only)."""
    from ats_bridge.client import stream
    from ats_bridge.recorder import flatten

    from .ats_driver import truck_state
    configs, t0 = {}, time.monotonic()
    gen = stream(retry=False)
    try:
        for m in gen:
            if m.get("t") == "config":
                configs[m["id"]] = m.get("attrs") or {}
            elif m.get("t") == "frame":
                st = truck_state(flatten(m), configs)
                if st is not None and (configs.get("trailer.0") or time.monotonic() - t0 > 1.0):
                    return {"x": st.x, "z": st.z, "yaw": st.yaw, "hitch": st.hitch or 0.0,
                            "steer": st.steer_eff or 0.0, "trailer": st.hitch is not None, "paused": st.paused}
            if time.monotonic() - t0 > timeout:
                break
    finally:
        gen.close()
    raise Refusal("no truck pose in telemetry (game running with the plugin, or deploy.fake_server on CDL_PORT_BASE?)"
                  "; pass --at X,Z[,YAW_DEG] to plan offline")


def parse_at(s):
    v = [float(x) for x in s.split(",")]
    if len(v) not in (2, 3):
        raise argparse.ArgumentTypeError("expected X,Z or X,Z,YAW_DEG")
    return {"x": v[0], "z": v[1], "yaw": math.radians(v[2]) if len(v) == 3 else None, "hitch": 0.0, "steer": 0.0}


# ---- 4a. slot shape ----------------------------------------------------------------------------------------
def shape_check(spec, expert):
    """(ok, reasons): is the slot shape (box width / depth, rig) inside what this expert was trained for?"""
    reasons = []
    w, D = spec["box"]["width"], spec["box"]["depth"]
    if is_slot_shape_expert(expert):
        from lofisim.slots import LayoutDist
        dist = LayoutDist()
        large = getattr(dist, "large_width", (5.0, 7.6)), getattr(dist, "large_depth", (20.0, 30.0))
        std = dist.width[0] - 0.05 <= w <= dist.width[1] + 0.05 and dist.depth[0] - 0.1 <= D <= dist.depth[1] + 0.1
        big = large[0][0] <= w <= large[0][1] + 0.05 and large[1][0] <= D <= large[1][1] + 0.1
        if not (std or big):
            reasons.append(f"slot {w:.2f} x {D:.2f} m outside the slot-shape expert's training range (width "
                           f"{dist.width[0]:g}-{dist.width[1]:g} x depth {dist.depth[0]:g}-{dist.depth[1]:g} m, or "
                           f"{large[0][0]:g}-{large[0][1]:g} x {large[1][0]:g}-{large[1][1]:g} m)")
        return not reasons, reasons
    from .bay import transfer_check
    res = transfer_check(spec)
    for c in res["checks"]:
        if c["status"] == "outside" and (c["check"].startswith("box ") or c["check"].startswith("rig ")):
            reasons.append(f"{c['check']} = {c['value']} (trained {c['training']})")
    return not reasons, reasons


def obstacles_in_box(spec, inset=0.3):
    """Obstacle dicts (scenario frame) overlapping the box shrunk by inset on every side."""
    from ats_map.scenario import box_point, obstacle_hits
    from lofisim.scenario import obstacles_of
    b = spec["box"]
    w, D = b["width"], b["depth"]
    rect = (*box_point(b, 0, D / 2), b["into_yaw"], D / 2 - inset, w / 2 - inset)
    return [o for o in obstacles_of(spec) if obstacle_hits(o, rect)]


# ---- 2-3. pickup -------------------------------------------------------------------------------------------
def pickup(pose, a, show):
    """ats_map extraction around the pose; returns (extract, fs, map_name, lesson_label)."""
    from ats_map.extract import Extractor
    from ats_map.hashfs import FileSystem, default_game_dir
    from ats_map.scenes import find_lesson, lesson_title, map_name_of
    game_dir = a.game_dir or default_game_dir()
    if game_dir is None:
        raise Refusal("ATS install not found: pass --game-dir or set CDL_ATS_DIR")
    fs = FileSystem.from_game_dir(game_dir)
    lesson_label, map_name = None, a.map
    if a.lesson:
        les = find_lesson(fs, a.lesson)
        lesson_label = f"{les.unit} ({lesson_title(fs, les)})"
        map_name = map_name or map_name_of(les.map_path)
    map_name = map_name or "usa"
    t0 = time.monotonic()
    cx, cz = a.centre if getattr(a, "centre", None) else (pose["x"], pose["z"])
    E = Extractor(fs)
    ex = E.extract(cx, cz, a.radius, map_name, a.lesson)
    ex.drivable = None
    # academy lessons keep ats_map's course yard: their trigger polygons are not a clean drivable outline and the
    # lesson ends when the rig leaves the course anyway
    if not getattr(a, "lot_only", False) and not a.lesson:
        from ats_map.drivable import DrivableMap
        t1 = time.monotonic()
        ex.drivable = DrivableMap(E._maps[map_name], E.defs, ex.areas, cx, cz, a.radius,
                                  must=[s.polygon or s.corners() for s in ex.slots])
        add_medians(ex)
        show(f"  drivable region: {len(ex.drivable.roads)} roads + paved areas rasterised, "
             f"{len(ex.drivable.medians)} median pieces as obstacles ({time.monotonic() - t1:.1f} s)")
    show(f"pickup: {map_name}{' / ' + lesson_label if lesson_label else ''}: {len(ex.slots)} slots, "
         f"{len(ex.obstacles)} obstacles, {len(ex.areas)} areas within {a.radius:g} m "
         f"({time.monotonic() - t0:.1f} s)")
    return ex, fs, map_name, lesson_label


def refit_start(spec, msgs):
    """None of ats_map's start variants is clear: try lofisim.slots.fit_setup_pose (set-up poses over (R, lead-in)
    with a clear footprint); on success write it as the spec start and return True."""
    try:
        from lofisim.slots import fit_setup_pose
        pose, (R, L) = fit_setup_pose(spec)
    except (ValueError, ImportError):
        return False
    spec["start"] = {"tractor_rear_axle": [round(float(pose[0]), 4), round(float(pose[1]), 4)],
                     "tractor_yaw": float(pose[2]), "hitch": 0.0}
    msgs.append(f"start = lofisim.slots.fit_setup_pose (R {R}, lead-in {L}): the first clear set-up pose")
    return True


def soft_kinds(a):
    """Obstacle kinds treated as soft course markers (encroachment penalties, ignored by the planners)."""
    from ats_map.kinds import SOFT_KINDS
    return () if getattr(a, "hard_cones", False) else SOFT_KINDS


def add_medians(ex):
    """Divided-road medians of the drivable map (ats_map.drivable) as extract.Obstacle objects in ex.obstacles."""
    from ats_map.extract import Obstacle
    for m in ex.drivable.medians:
        ex.obstacles.append(Obstacle("rect", tuple(m["center"]), m["yaw"], m["half_length"], m["half_width"],
                                     label=m["label"], source="map road"))


def slot_drivable(ex, i, pose, show=None):
    """World polygon of the drivable region (lot + roads) holding slot i, or None (then the yard is the lot only).
    Notes when the truck is not connected to it."""
    dm = getattr(ex, "drivable", None)
    if dm is None:
        return None
    s = ex.slots[i]
    seeds = [tuple(s.center)] + ([(pose["x"], pose["z"])] if pose else [])
    reg = dm.region(seeds)
    if show:
        for n in reg.notes:
            show(f"  note: slot {i}: {n}")
    return reg.polygon if len(reg.polygon) >= 3 else None


def slot_order(ex, pose):
    return sorted(range(len(ex.slots)), key=lambda i: math.hypot(ex.slots[i].center[0] - pose["x"],
                                                                 ex.slots[i].center[1] - pose["z"]))


def choose_slot(ex, pose, a, base, expert, stamp, name, game_version, lesson_label, show, setup_check=None):
    """(index, spec, msgs, tried): the nearest slot passing the quick checks (and setup_check(spec) -> (number of
    clear set-up poses, reason), cheap once the slot shape's sweep library is cached), or --slot."""
    from ats_map.scenario import build_spec
    order = slot_order(ex, pose)
    if a.slot != "nearest":
        i = int(a.slot)
        if not 0 <= i < len(ex.slots):
            raise Refusal(f"--slot {i}: only {len(ex.slots)} slots (see --list)")
        order = [i]
    if not order:
        raise Refusal(f"no parking/docking slot within {a.radius:g} m of the truck (try --radius, or --lesson for "
                      "the Driving Academy)")
    tried = []
    for i in order[:a.max_slots]:
        spec, msgs = build_spec(base, ex, i, name, stamp, game_version, lesson_label,
                                drivable=slot_drivable(ex, i, pose, show), soft=soft_kinds(a))
        why = []
        _, reasons = shape_check(spec, expert)
        why += reasons
        if any(m.startswith("no collision-free start") for m in msgs) and not refit_start(spec, msgs):
            why.append("no collision-free set-up pose near the slot")
        inside = obstacles_in_box(spec)
        if inside:
            why.append(f"{len(inside)} obstacle(s) inside the slot: "
                       + ", ".join(sorted({o.get('label') or o.get('kind', '?') for o in inside}))[:120])
        shape = list(why)
        if not why and setup_check is not None:
            n_clear, reason = setup_check(spec)
            if n_clear == 0:  # None: not checked (no cached library for a layout-observing expert): defer
                why.append(reason)
        s = ex.slots[i]
        dist = math.hypot(s.center[0] - pose["x"], s.center[1] - pose["z"])
        tried.append({"slot": i, "kind": s.kind, "distance_m": round(dist, 1), "size": [round(s.width, 2),
                      round(s.length, 2)], "refused": why, "shape": shape})
        if not why:
            return i, spec, msgs, tried
        show(f"  slot {i} ({s.kind}, {dist:.0f} m): skipped: {'; '.join(why)}")
    # none passed: report on the nearest slot whose shape fits (its set-up check explains the refusal), else the
    # nearest slot
    i = next((t["slot"] for t in tried if not t["shape"]), order[0])
    spec, msgs = build_spec(base, ex, i, name, stamp, game_version, lesson_label,
                            drivable=slot_drivable(ex, i, pose, show), soft=soft_kinds(a))
    return i, spec, msgs, tried


# ---- summaries ---------------------------------------------------------------------------------------------
def summary(spec):
    from ats_bridge.scorer import scenario_obstacles
    from ats_map.kinds import kind_of
    b, ms = spec["box"], spec.get("map_source") or {}
    sl = ms.get("slot") or {}
    yard = spec["yard"]["polygon"]
    xs, zs = [p[0] for p in yard], [p[1] for p in yard]
    area = 0.5 * abs(sum(p[0] * q[1] - q[0] * p[1] for p, q in zip(yard, yard[1:] + yard[:1])))
    into_world = (ms.get("box_world") or {}).get("into_yaw")
    if into_world is None:
        into_world = b["into_yaw"] + ((spec.get("world_origin") or {}).get("yaw") or 0.0)
    kinds = collections.Counter(kind_of(o) for o in scenario_obstacles(spec))  # soft cones included
    opening = (ms.get("box_world") or {}).get("opening")
    o = spec.get("world_origin") or {}
    if opening is None and None not in (o.get("x"), o.get("z"), o.get("yaw")):
        from ats_bridge.geometry import local_to_world
        opening = [round(v, 3) for v in local_to_world(o["x"], o["z"], o["yaw"], *b["opening_center"])]
    return {"slot": {"index": sl.get("index"), "kind": sl.get("kind", "box"), "source": sl.get("source"),
                     "width_m": round(b["width"], 2), "depth_m": round(b["depth"], 2),
                     "size": sl.get("size", "from the scenario"), "opening_end": sl.get("opening_end"),
                     "backing_heading_deg": round(math.degrees(into_world) % 360, 1),
                     "opening_world": opening},
            "obstacles": dict(sorted(kinds.items(), key=lambda kv: -kv[1])),
            "yard": {"bbox_m": [round(max(xs) - min(xs), 1), round(max(zs) - min(zs), 1)], "area_m2": round(area),
                     "corners": len(yard)}}


def show_summary(s, show):
    sl = s["slot"]
    show(f"slot: {sl['kind']} {sl['width_m']:g} x {sl['depth_m']:g} m ({sl['size']}), backing in heading "
         f"{sl['backing_heading_deg']:g} deg (world yaw), opening at {sl['opening_world']}"
         + (f", {sl['source']}" if sl.get("source") else ""))
    obs = ", ".join(f"{n} {k}" for k, n in s["obstacles"].items()) or "none"
    show(f"obstacles: {sum(s['obstacles'].values())} ({obs})")
    y = s["yard"]
    show(f"yard: {y['bbox_m'][0]:g} x {y['bbox_m'][1]:g} m bounding box, {y['area_m2']} m2 ({y['corners']} corners)")


# ---- 4b-c. set-up poses and route ------------------------------------------------------------------------
def scenario_pose(spec, pose):
    """World pose dict -> (x, z, yaw, hitch) in the scenario frame (yaw None -> facing the set-up pose)."""
    from ats_bridge.geometry import wrap
    from ats_bridge.scorer import to_local
    o = spec["world_origin"]
    x, z = to_local(o["x"], o["z"], o["yaw"], pose["x"], pose["z"])
    if pose.get("yaw") is None:
        sx, sz = spec["start"]["tractor_rear_axle"]
        yaw = math.atan2(-(sx - x), -(sz - z))
    else:
        yaw = wrap(pose["yaw"] - o["yaw"])
    return [x, z, yaw, pose.get("hitch") or 0.0]


def clear_setups(spec, expert, a, show, build_missing=True):
    """(number of clear set-up candidates, refusal reason or None) from the sweep library (no route planning).
    build_missing=False and no cached library: (None, reason) = not checked."""
    from lofisim import sweeps as SW
    lib = SW.library(spec, expert, SW.BuildConfig(rollouts=a.rollouts), rebuild=False, workers=a.workers,
                     show=lambda m: None if "cached" in m else show(m), build_missing=build_missing)
    if lib is None:
        return None, "set-up poses checked when locked (no sweep library for this layout yet)"
    sw = SW.for_spec(lib, spec, yard_tol=getattr(a, "yard_tol", 0.0))
    _, sc = SW.nominal_params(spec)
    ok, _ = SW.clear_handoffs(sw, sc, a.sweep_margin, a.min_success)
    if ok.numel():
        return int(ok.numel()), None
    if int((lib.success >= a.min_success).sum()) == 0:
        return 0, "the expert does not dock reliably in this slot shape in simulation"
    if int((sw.success >= a.min_success).sum()) == 0:
        return 0, "yard too small for the expert's sweep"
    return 0, "game obstacles block the expert's sweep from every set-up pose"


def fitted_setup(spec, expert, start, a, show):
    """Slot-shape expert: the simulation-checked set-up pose of rl.expert.eval_slots.choose_setup (lofisim.slots
    setup_pose over (R, lead-in) candidates, `per` attempts each in this layout) and a route to it. Returns the
    plan_setup() tuple, or None (no route): then the sweep library decides. Raises Refusal when the slot leaves no
    room to pull up at the box mouth (lofisim.multi.pullup_room) or no candidate reaches --fit-success (simulated
    under the measured handoff errors and the deploy steering lag, rl.expert.eval_slots.choose_setup)."""
    import torch

    from lofisim import sweeps as SW
    from lofisim.multi import MIN_PULLUP_ROOM, pullup_room
    from rl.expert.eval_slots import choose_setup
    from rl.export import load_expert_batched

    from .route_drive import RouteDriveConfig, plan_route
    room, need = pullup_room(spec), getattr(a, "min_pullup_room", MIN_PULLUP_ROOM)
    if need is not None and room < need:
        raise Refusal(f"no room to pull up at the slot: {room:.1f} m of yard beyond a straight rig at the box mouth "
                      f"(needs {need:g} m, --min-pullup-room); a misaligned entry could not be corrected")
    t0 = time.monotonic()
    f = load_expert_batched(str(expert))
    try:
        best, table = choose_setup(spec, f, per=a.fit_per)
    except ValueError as e:
        show(f"set-up fit: {e}")
        return None
    rank = sorted(table.items(), key=lambda kv: -kv[1])
    show(f"set-up fit (choose_setup, {a.fit_per} sims each, {time.monotonic() - t0:.0f} s): best "
         + ", ".join(f"R {k[0]:g} lead {k[1]:g}: {v:.2f}" for k, v in rank[:3]))
    p = max(table.values())
    if p < a.fit_success:
        raise Refusal(f"no set-up pose docks reliably: best {p:.2f} < {a.fit_success:g} in {a.fit_per} simulations "
                      "per candidate under the measured handoff errors (data/route/handoff_noise.json) and the "
                      "deploy steering lag")
    params, sc = SW.nominal_params(spec)
    t1 = time.monotonic()
    path, info = plan_route(sc, params, torch.tensor(start, dtype=torch.float32), torch.tensor(best),
                            0.0, RouteDriveConfig(plan_timeout=a.plan_time))
    out = {"library": {"key": "choose_setup", "time_s": round(time.monotonic() - t0, 1)},
           "fit": {f"R{k[0]:g}_lead{k[1]:g}": round(v, 3) for k, v in rank},
           "route": {"status": "ok" if path is not None else "no_route", "plan_s": round(time.monotonic() - t1, 1),
                     "length_m": None if path is None else round(float(path[-1, 6]), 1),
                     "legs": None if path is None else _legs(path), "tries": info.get("tries")}}
    if path is None:
        show("  no route to the fitted set-up pose: falling back to the sweep library")
        return None
    out["handoff"] = {"candidate": -1, "is_spec_start": False, "pose": [round(float(v), 4) for v in best],
                      "success": round(p, 3), "sweep_clearance_m": None, "source": "choose_setup"}
    out["path"] = path
    from ats_bridge.geometry import local_to_world
    o = spec["world_origin"]
    out["route_world"] = [[round(c, 2) for c in local_to_world(o["x"], o["z"], o["yaw"], float(r[0]), float(r[1]))]
                          + [int(r[5])] for r in path[::2]]
    out["status"] = "ok"
    show(f"route: ok, {out['route']['length_m']} m in {len(out['route']['legs'])} legs to the fitted set-up "
         f"{out['handoff']['pose']} (sim success {p:.2f}), planned in {out['route']['plan_s']} s")
    return out, None, sc, params


def plan_setup(spec, expert, start, a, show):
    """Feasibility of set-up poses and the route. Returns a dict (status ok | refused reason, handoff, path...)."""
    import torch

    from lofisim import sweeps as SW
    from lofisim.route import Planner, RouteConfig, dubins_length, plan_docking
    out = {}
    t0 = time.monotonic()
    if SW.observes_layout(str(expert)) and not getattr(a, "no_fit", False):
        fit = fitted_setup(spec, expert, start, a, show)
        if fit is not None:
            return fit
    lib = SW.library(spec, expert, SW.BuildConfig(rollouts=a.rollouts), rebuild=a.rebuild_sweeps,
                     workers=a.workers, show=show)
    out["library"] = {"key": lib.meta.get("key"), "build_s": lib.meta.get("build_s"),
                      "time_s": round(time.monotonic() - t0, 1)}
    sw = SW.for_spec(lib, spec, yard_tol=getattr(a, "yard_tol", 0.0))
    params, sc = SW.nominal_params(spec)
    ok, clr = SW.clear_handoffs(sw, sc, a.sweep_margin, a.min_success)
    reliable = int((sw.success >= a.min_success).sum())
    total_reliable = int((lib.success >= a.min_success).sum())
    out["candidates"] = {"total": len(lib.cells), "reliable": total_reliable, "inside_yard": reliable,
                         "clear": int(ok.numel()), "start_is_candidate": sw.meta["start_row"] is not None}
    show(f"set-up poses: {total_reliable} of {len(lib.cells)} candidates dock reliably in simulation "
         f"(>= {a.min_success:.0%}), {reliable} keep the sweep inside the yard, {ok.numel()} also clear the "
         f"obstacles by {a.sweep_margin:g} m")
    if ok.numel() == 0:
        if total_reliable == 0:
            why = "the expert does not dock reliably in this slot shape in simulation"
        elif reliable == 0:
            why = "the yard is too small for the expert's sweep (every reliable set-up pose leaves the yard)"
        else:
            why = "game obstacles block the expert's sweep from every reliable set-up pose"
        out["status"] = f"no clear set-up pose: {why}"
        return out, sw, sc, params
    st = torch.tensor(start, dtype=torch.float32)
    cfg = RouteConfig(time_cap=a.plan_time)
    t1 = time.monotonic()
    if a.no_route_check:
        k = int(ok[0])
        dock, path, status = None, None, "skipped"
    else:
        # tiers: candidates near the trained set-up pose first (they transfer best), then all of them
        trained = spec["start"]["tractor_rear_axle"] + [spec["start"]["tractor_yaw"]]
        near = SW.near_trained(sw, trained, a.near_pos, math.radians(a.near_yaw))
        tiers = [near, list(range(len(sw.cells)))] if near else [list(range(len(sw.cells)))]
        path, status, k, dock = None, "no_clear_handoff", -1, None
        from .route_drive import big_yard
        far = big_yard(sc) and float(torch.hypot(st[0] - trained[0], st[1] - trained[1])) >= 60.0
        for rows in tiers:
            sub = SW.subset(sw, rows)
            if far:  # a truck out on the road: corridor along the roads + planner (deploy.road_route)
                from .road_route import plan_two_stage
                okl, _ = SW.clear_handoffs(sub, sc, a.sweep_margin, a.min_success)
                okl = okl.tolist()
                path, status, kk = None, "no_clear_handoff" if not okl else "no_route", -1
                if okl:
                    d = torch.hypot(sub.poses[okl][:, 0] - st[0], sub.poses[okl][:, 1] - st[1])
                    d = torch.where(torch.tensor(okl) == 0, -1.0, d)
                    for j in torch.argsort(d).tolist()[:a.max_tries]:
                        path, two = plan_two_stage(sc, params, st, sub.poses[okl[j]], cfg)
                        out.setdefault("two_stage", []).append(two)
                        if path is not None:
                            status, kk = "ok", okl[j]
                            break
            elif sc.has_obstacles:
                dock = plan_docking(sc, params, st, sub, cfg, a.sweep_margin, a.min_success, a.max_tries)
                path, status, kk = dock.path, dock.status, dock.candidate
            else:  # plan_docking ignores the library without obstacles: still skip candidates leaving the yard
                okl = [j for j in range(len(rows)) if float(sub.success[j]) >= a.min_success]
                path, status, kk = None, "no_clear_handoff" if not okl else "no_route", -1
                if okl:
                    d = dubins_length(st[None, :3].expand(len(okl), 3), sub.poses[okl][:, :3], cfg.heur_radius)
                    d = torch.where(torch.tensor(okl) == 0, -1.0, d)
                    for j in torch.argsort(d).tolist()[:a.max_tries]:
                        pl = Planner(sc, params, cfg, goal=sub.poses[okl[j]])
                        path = pl.plan(st)
                        if path is not None:
                            status, kk = "ok", okl[j]
                            break
            if path is not None:
                k = rows[kk]
                break
    out["route"] = {"status": status, "plan_s": round(time.monotonic() - t1, 1),
                    "length_m": None if path is None else round(float(path[-1, 6]), 1),
                    "legs": None if path is None else _legs(path)}
    if status not in ("ok", "skipped"):
        why = {"no_route": "no route from the truck to any clear set-up pose (truck outside the yard, boxed in, or "
                           "planning time cap)", "no_clear_handoff": "no clear set-up pose"}.get(status, status)
        if dock is not None:
            out["route"]["tried"] = dock.tried
        out["status"] = f"no route: {why}"
        return out, sw, sc, params
    out["handoff"] = {"candidate": int(k), "is_spec_start": int(k) == 0 and sw.meta["start_row"] is not None,
                      "pose": [round(float(v), 4) for v in sw.poses[k].tolist()],
                      "success": round(float(sw.success[k]), 3),
                      "sweep_clearance_m": None if math.isinf(float(clr[k])) else round(float(clr[k]), 2)}
    out["path"] = path
    if path is not None:
        from ats_bridge.geometry import local_to_world
        o = spec["world_origin"]
        out["route_world"] = [[round(c, 2) for c in local_to_world(o["x"], o["z"], o["yaw"], float(r[0]), float(r[1]))]
                              + [int(r[5])] for r in path[::2]]
    out["status"] = "ok"
    show(f"route: {status}" + ("" if path is None else f", {out['route']['length_m']} m in "
                                                        f"{len(out['route']['legs'])} legs {out['route']['legs']}")
         + f" to set-up candidate {k} (sim success {float(sw.success[k]):.2f}, sweep clearance "
           f"{out['handoff']['sweep_clearance_m']} m), planned in {out['route']['plan_s']} s")
    return out, sw, sc, params


def _legs(path):
    from lofisim.route import PS, legs
    return [[int(d), round(float(path[e, PS] - path[s, PS]), 1)] for s, e, d in legs(path)]


def apply_handoff(spec, plan):
    """If the chosen set-up is not the spec start, make it the start (runners route there, then hand off)."""
    from ats_bridge.geometry import local_to_world, wrap
    h = plan["handoff"]
    spec["handoff"] = {k: v for k, v in h.items() if k != "pose"}
    spec["handoff"]["library"] = plan["library"]["key"]
    if h["is_spec_start"]:
        return False
    x, z, yaw, hitch = h["pose"]
    spec["handoff"]["trained_start"] = spec["start"]
    spec["start"] = {"tractor_rear_axle": [x, z], "tractor_yaw": yaw, "hitch": hitch}
    o = spec["world_origin"]
    ms = spec.get("map_source")
    if ms is not None:
        wx, wz = local_to_world(o["x"], o["z"], o["yaw"], x, z)
        ms["start_world"] = {"tractor_rear_axle": [round(wx, 3), round(wz, 3)],
                             "tractor_yaw": round(wrap(yaw + o["yaw"]), 5), "variant": "sweep-library set-up"}
    return True


def write_spec(spec, out, head):
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(head + yaml.safe_dump(spec, sort_keys=False))


def plan_png(spec, path, truck, out):
    """Headless live-map picture (ats_bridge.livemap.render_png): target slot, other slots, obstacles by kind, the
    set-up ghost rig, the planned route and the truck."""
    from ats_bridge.livemap import render_png
    route = None
    if path is not None:
        route = {"path": [[float(r[0]), float(r[1]), int(r[5])] for r in path]}
    out.parent.mkdir(parents=True, exist_ok=True)
    return render_png(spec, out, route, truck=truck, title=f"deploy.auto plan: {spec['name']}",
                      extent=[truck[:2]] if truck is not None else None)


# ---- 5-6. map and runner ---------------------------------------------------------------------------------
def launch_map(scenario, show):
    from ats_bridge.hub import running
    p = subprocess.Popen([sys.executable, "-m", "ats_bridge.livemap", "--scenario", str(scenario)], cwd=ROOT,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    for _ in range(60):  # the map starts the hub; the runner must then share it, not race it for the plugin
        if running() or p.poll() is not None:
            break
        time.sleep(0.1)
    show(f"live map: pid {p.pid}" + ("" if running() else " (hub not up yet)"))
    return p


def run_runner(kind, scenario, expert, extra, show):
    argv = ["--scenario", str(scenario), "--yard-confirmed", *extra]
    if "--expert" not in extra:
        argv[2:2] = ["--expert", str(expert)]
    show(f"run: python -m deploy.{kind} {' '.join(argv)}")
    if kind == "expert":
        from .expert import main as runner
    else:
        from .coach import main as runner
    return runner(argv, show=show)


# ---- main ----------------------------------------------------------------------------------------------------
def build_parser():
    ap = argparse.ArgumentParser(prog="python -m deploy.auto", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="Flags after -- are passed to deploy.expert / deploy.coach unchanged.")
    ap.add_argument("--at", type=parse_at, help="world X,Z[,YAW_DEG] instead of telemetry (offline)")
    ap.add_argument("--scenario", type=Path, help="skip the pickup: check, plan and run this anchored spec")
    ap.add_argument("--map", default=None, help="map under map/ (default usa, or the lesson's)")
    ap.add_argument("--lesson", default=None, help="Driving Academy lesson (training_course = Factory Frenzy)")
    ap.add_argument("--radius", type=float, default=120.0)
    ap.add_argument("--centre", type=lambda v: tuple(float(c) for c in v.split(",")), default=None,
                    help="world X,Z of the map query (default: the truck); deploy.roam passes its query centre so "
                         "--slot indices match what its map shows")
    ap.add_argument("--slot", default="nearest", help="nearest (passing the quick checks) or an index from --list")
    ap.add_argument("--max-slots", type=int, default=12, help="slots tried by the nearest-first search")
    ap.add_argument("--lot-only", action="store_true", help="yard = the depot's paved lot only (no roads: a truck "
                                                            "on the road is then outside the yard)")
    ap.add_argument("--hard-cones", action="store_true", help="treat the map's cones and kerbs as hard obstacles "
                                                              "(default: soft course markers, contact = encroachment)")
    ap.add_argument("--yard-tol", type=float, default=1.0, help="m a set-up candidate's sweep may cross the "
                                                                "drivable-region outline (raster accuracy)")
    ap.add_argument("--list", action="store_true", help="print the slots near the truck and exit")
    ap.add_argument("--base", type=Path, default=BASE)
    ap.add_argument("--out", type=Path, default=None, help="scenario YAML (default scenarios/<base>_auto_<stamp>)")
    ap.add_argument("--game-dir", type=Path, default=None)
    ap.add_argument("--expert", default=None, help=f"default: first deployable (25- or 32-key) of {', '.join(EXPERTS)} in {MODELS.name}/")
    ap.add_argument("--sweep-margin", type=float, default=0.5, help="m between an expert sweep and obstacles")
    ap.add_argument("--min-success", type=float, default=0.95)
    ap.add_argument("--rollouts", type=int, default=8, help="sweep library rollouts per candidate (build only)")
    ap.add_argument("--rebuild-sweeps", action="store_true")
    ap.add_argument("--workers", type=int, default=None, help="sweep build processes (default: all cores)")
    ap.add_argument("--plan-time", type=float, default=15.0, help="s per route planning try")
    ap.add_argument("--max-tries", type=int, default=4, help="set-up candidates tried by the route planner")
    ap.add_argument("--near-pos", type=float, default=7.0, help="m: set-up candidates this near the trained one "
                                                                "are tried first")
    ap.add_argument("--near-yaw", type=float, default=12.0, help="deg, with --near-pos")
    ap.add_argument("--fit-success", type=float, default=0.8, help="slot-shape expert: a choose_setup set-up pose "
                                                                    "with at least this sim success is used")
    ap.add_argument("--min-pullup-room", type=float, default=None, help="slot-shape expert: refuse a slot with less "
                    "than this many m of yard beyond a straight rig at the box mouth (lofisim.multi.pullup_room); "
                    "default: not checked")
    ap.add_argument("--fit-per", type=int, default=64, help="choose_setup simulations per candidate pose")
    ap.add_argument("--no-fit", action="store_true", help="skip choose_setup (sweep library only)")
    ap.add_argument("--no-route-check", action="store_true")
    ap.add_argument("--force", action="store_true", help="continue after a refusal (slot shape or set-up check)")
    ap.add_argument("--no-map", action="store_true")
    ap.add_argument("--run", choices=("expert", "coach"), default=None)
    ap.add_argument("--yard-confirmed", action="store_true", help="the yard is clear: the truck may move")
    return ap


def main(argv=None, show=print):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--roam" in argv:
        from .roam import main as roam
        argv.remove("--roam")
        return roam(argv)
    extra = []
    if "--" in argv:
        k = argv.index("--")
        argv, extra = argv[:k], argv[k + 1:]
    ap = build_parser()
    a = ap.parse_args(argv)
    if a.run and not a.yard_confirmed:
        show("refusing to move the truck: confirm the yard is clear with --yard-confirmed "
             "(without --run nothing moves)")
        return 2
    expert = Path(a.expert) if a.expert and a.expert != "planner" else (a.expert or default_expert(show))
    dim = expert_input_dim(expert)
    if dim not in DEPLOYABLE:
        show(f"REFUSED: {expert} takes a {dim}-key observation; the deploy runners and the sweep library feed the "
             f"{DEPLOY_OBS}-key expert contract (rl.export.EXPERT_KEYS) or the {SLOT_OBS}-key slot-shape contract "
             "(+ lofisim.multi.LAYOUT_OBS)")
        return REFUSED
    stamp = time.strftime("%Y%m%d_%H%M%S")
    record = {"stamp": stamp, "expert": str(expert), "steps": {}}
    T = {}
    try:
        # 1. pose
        t = time.monotonic()
        pose = a.at if a.at else (None if a.scenario and a.no_route_check else telemetry_pose())
        T["pose"] = time.monotonic() - t
        if pose is not None:
            show(f"truck: world ({pose['x']:.2f}, {pose['z']:.2f})"
                 + (f", yaw {math.degrees(pose['yaw']):.1f} deg" if pose.get("yaw") is not None else ", yaw unknown")
                 + (f", hitch {math.degrees(pose['hitch']):.1f} deg" if pose.get("trailer") else "")
                 + (" (--at)" if a.at else " (telemetry)"))
            if pose.get("paused"):
                show("  note: the game is paused")
        record["pose"] = pose
        # 2-3. pickup + scenario
        t = time.monotonic()
        if a.scenario:
            from ats_bridge.scorer import load_scenario
            spec = load_scenario(a.scenario)
            if not spec.get("world_origin") or None in spec["world_origin"].values():
                raise Refusal(f"{a.scenario} has no world_origin (anchor it, or let deploy.auto pick a slot)")
            out = a.out or ROOT / "scenarios" / f"{Path(a.scenario).stem}_auto_{stamp}.yaml"
            head = f"# deploy.auto copy of {a.scenario} (set-up pose checked against its obstacles).\n"
            ok, reasons = shape_check(spec, expert)
            inside = obstacles_in_box(spec)
            if inside:
                reasons.append(f"{len(inside)} obstacle(s) inside the slot")
            ex = idx = None
        else:
            from ats_map.scenario import game_version
            base = yaml.safe_load(Path(a.base).read_text())
            ex, fs, _map, lesson_label = pickup(pose, a, show)
            if a.list:
                for i in slot_order(ex, pose):
                    s = ex.slots[i]
                    show(f"  [{i}] {s.kind:16s} {s.width:.1f} x {s.length:.1f} m"
                         f"{' (nominal)' if s.nominal_size else ''}  "
                         f"{math.hypot(s.center[0] - pose['x'], s.center[1] - pose['z']):5.0f} m  {s.source}")
                return 0
            out = a.out or ROOT / "scenarios" / f"{base['name']}_auto_{stamp}.yaml"
            if out.exists():
                raise Refusal(f"{out} exists: refusing to overwrite")
            from lofisim.sweeps import observes_layout
            per_layout = observes_layout(str(expert))  # slot-shape expert: one library per layout, ~30 s each
            check = None if a.slot != "nearest" else (
                lambda sp: clear_setups(sp, expert, a, show, build_missing=not per_layout))
            idx, spec, msgs, tried = choose_slot(ex, pose, a, base, expert, stamp, out.stem, game_version(fs),
                                                 lesson_label, show, check)
            record["slots_tried"] = tried
            reasons = next((s["shape"] for s in tried if s["slot"] == idx), [])
            ok = not reasons
            head = (f"# deploy.auto: map-derived scenario (ats_map.scenario, slot {idx}: {ex.slots[idx].kind}, "
                    f"{ex.slots[idx].source}). Geometry comes from the game files: regenerate rather than edit.\n")
            for m in msgs:
                show(f"  note: {m}")
        T["pickup"] = time.monotonic() - t
        record["scenario"] = str(out)
        s = summary(spec)
        record["summary"] = s
        show_summary(s, show)
        write_spec(spec, out, head)
        if ex is not None:
            from ats_map.scenario import preview_scenario
            png = preview_scenario(ex, spec, idx, out.with_suffix(".png"))
            show(f"scenario: {_rel(out)}  (preview {Path(png).name})")
        else:
            show(f"scenario: {out}")
        # 4. checks
        t = time.monotonic()
        if not ok:
            msg = "slot outside the expert's range: " + "; ".join(reasons)
            if is_slot_shape_expert(expert):
                msg += f" (expert {Path(str(expert)).name})"
            elif (MODELS / SLOT_SHAPE_EXPERT).exists():
                msg += (f" (expert {Path(str(expert)).name}). The slot-shape expert {SLOT_SHAPE_EXPERT} exists: "
                        f"pass --expert {MODELS.relative_to(ROOT) / SLOT_SHAPE_EXPERT}")
            else:
                msg += (f". The slot-shape expert ({MODELS.relative_to(ROOT) / SLOT_SHAPE_EXPERT}, being trained "
                        "by rl.expert.train_slots) is meant for such slots; deploy.auto uses it once it exists")
            record["steps"]["shape"] = {"ok": False, "reasons": reasons}
            if not a.force:
                raise Refusal(msg)
            show(f"WARNING (--force): {msg}")
        else:
            show(f"check: slot shape inside the training range of {Path(str(expert)).name}")
            record["steps"]["shape"] = {"ok": True}
        start = scenario_pose(spec, pose) if pose is not None else list(map(float, [
            *spec["start"]["tractor_rear_axle"], spec["start"]["tractor_yaw"], spec["start"]["hitch"]]))
        plan, *_ = plan_setup(spec, expert, start, a, show)
        T["check"] = time.monotonic() - t
        path = plan.pop("path", None)
        record["steps"]["setup"] = plan
        if plan["status"] != "ok":
            if not a.force:
                raise Refusal(plan["status"])
            show(f"WARNING (--force): {plan['status']}")
        else:
            if apply_handoff(spec, plan):
                show(f"  set-up pose moved off the trained start to candidate {plan['handoff']['candidate']} "
                     f"{plan['handoff']['pose']} (scenario frame): written as the scenario start")
            write_spec(spec, out, head)
        _save(record, out)  # the plan (route_world) is readable now, before a long run (deploy.roam draws it)
        pp = plan_png(spec, path, start if pose is not None else None, OUT / f"{out.stem}_plan.png")
        show(f"plan picture: {_rel(pp)}")
        # 5. map
        if not a.no_map:
            launch_map(out, show)
        # 6. run
        code = 0
        if a.run:
            t = time.monotonic()
            code = run_runner(a.run, out, expert, extra, show)
            T["run"] = time.monotonic() - t
            record["run"] = {"runner": a.run, "exit": code}
        else:
            show("not driving (add --run expert|coach --yard-confirmed to dock)")
        record["timings_s"] = {k: round(v, 1) for k, v in T.items()}
        show("timings: " + ", ".join(f"{k} {v:.1f} s" for k, v in T.items()))
        _save(record, out)
        return code
    except Refusal as e:
        record["refused"] = str(e)
        show(f"REFUSED: {e}")
        if "scenario" in record:
            _save(record, Path(record["scenario"]))
        return REFUSED


def _rel(p):
    p = Path(p)
    return p.relative_to(ROOT) if p.is_relative_to(ROOT) else p


def _save(record, scenario):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{Path(scenario).stem}.json").write_text(json.dumps(record, indent=2, default=str) + "\n")


if __name__ == "__main__":
    sys.exit(main())
