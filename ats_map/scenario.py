"""Write an anchored alley-dock scenario for a real parking/docking slot found in the game's own map data.

    uv run python -m ats_map.scenario --at X,Z [--map usa] [--slot nearest|N] [--radius 120]
                                       [--base scenarios/alley_dock_v1_vnl56.yaml] [--out scenarios/NAME.yaml]
    uv run python -m ats_map.scenario --at 1763,2400 --lesson training_course     # Driving Academy lesson
    uv run python -m ats_map.scenario --from-telemetry [--lesson ...]              # truck's current position
    uv run python -m ats_map.scenario --at X,Z --list                              # list slots, write nothing

Reads the installed game archives (read-only; CDL_ATS_DIR or the default Steam path), finds slots, static
obstacles and drivable areas within --radius (ats_map.extract), picks a slot and writes a scenario with the same
schema as deploy.virtual / deploy.bay specs: the base spec's scenario frame and calibrated rig, the box = the slot
(width/depth from the slot, cones scaled onto its side lines, C3 depth adjusted), world_origin mapping the box onto
the slot, a collision-free start pose, the yard (base yard rectangle grown to hold the box, clipped to the depot's
paved area when the map gives one) and the static obstacles inside it (`obstacles_world`, ATS world frame, like
deploy.obstacles captures; --obstacle-frame scenario writes them to `obstacles` instead). World-frame copies of
box, yard, start and all candidate slots are in the `map_source` section. A top-down preview PNG is written next
to the YAML. --from-telemetry reads one frame through ats_bridge.client (read-only; nothing is sent to the game).

Telemetry does not say which map is loaded: the Driving Academy runs on its own map (academy/midwest_town) whose
coordinates overlap the USA map, so pass --lesson (or --map academy/midwest_town) for academy sessions.
"""
from __future__ import annotations

import argparse
import copy
import math
import sys
import time
from pathlib import Path

import yaml

from ats_bridge.geometry import local_to_world, wrap
from ats_map.extract import Extractor, Slot
from ats_map.geom import (
    clip_polygon,
    frame_to_world,
    point_in_polygon,
    polygon_area,
    rect_corners,
    world_to_frame,
)
from ats_map.hashfs import FileSystem, default_game_dir
from ats_map.scenes import find_lesson, lesson_title, map_name_of

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "scenarios/alley_dock_v1_vnl56.yaml"


class ScenarioError(ValueError):
    pass


# ---- frames (same conventions as deploy.bay) ----------------------------------------------------------------
def fwd(yaw):
    return (-math.sin(yaw), -math.cos(yaw))


def right(yaw):
    return (math.cos(yaw), -math.sin(yaw))


def box_frame(box, x, z):
    ox, oz = box["opening_center"]
    f, r = fwd(box["into_yaw"]), right(box["into_yaw"])
    dx, dz = x - ox, z - oz
    return dx * r[0] + dz * r[1], dx * f[0] + dz * f[1]


def box_point(box, u, d):
    ox, oz = box["opening_center"]
    f, r = fwd(box["into_yaw"]), right(box["into_yaw"])
    return [ox + u * r[0] + d * f[0], oz + u * r[1] + d * f[1]]


def origin_for_box(base_box, opening_world, into_yaw_world):
    """world_origin (x, z, yaw) mapping the base spec's box onto the slot (as deploy.bay.origin_for_box)."""
    oyaw = wrap(into_yaw_world - base_box["into_yaw"])
    bx, bz = base_box["opening_center"]
    wx, wz = local_to_world(0.0, 0.0, oyaw, bx, bz)
    return opening_world[0] - wx, opening_world[1] - wz, oyaw


def slot_box(slot: Slot, end="front"):
    """(opening centre world, into_yaw world). end='front': the opening is the slot's front end (where the tractor
    is when a trailer is parked in the game's orientation; docks: the dock face is at the rear) and backing in
    travels against the parked heading. end='rear': the other end (the rig ends up facing the other way)."""
    f = fwd(slot.yaw)
    k = 1.0 if end == "front" else -1.0
    opening = (slot.center[0] + k * f[0] * slot.length / 2, slot.center[1] + k * f[1] * slot.length / 2)
    return opening, wrap(slot.yaw + math.pi) if end == "front" else wrap(slot.yaw)


def free_end(slot: Slot, obstacles, probe=25.0):
    """'front' or 'rear': the slot end with less obstacle area in a probe rectangle beyond it (ties: front).
    Docks (spawn-point slots, rear at the dock face) are always 'front'."""
    if slot.nominal_size:
        return "front"
    f = fwd(slot.yaw)
    score = {}
    for end, k in (("front", 1.0), ("rear", -1.0)):
        c = (slot.center[0] + k * f[0] * (slot.length / 2 + probe / 2),
             slot.center[1] + k * f[1] * (slot.length / 2 + probe / 2))
        rect = (*c, slot.yaw, probe / 2, slot.width / 2 + 3.0)
        total = 0.0
        for o in obstacles:
            s = o.schema()
            if obstacle_hits(s, rect):
                total += math.pi * o.radius ** 2 if o.type == "circle" else 4 * o.half_length * o.half_width
        score[end] = total
    return "rear" if score["rear"] < score["front"] - 1.0 else "front"


# ---- rig footprint and clearances (scenario frame, pure Python) ------------------------------------------------
def rig_rects(spec, x, z, yaw, hitch=0.0):
    """[(cx, cz, yaw, hl, hw)] for tractor and trailer, tractor rear axle at (x, z) (as lofisim Scenario.rects)."""
    t, r = spec["rig"]["tractor"], spec["rig"]["trailer"]
    f = fwd(yaw)
    front, back = t["L1"] + t["front_overhang"], t["rear_overhang"]
    c1 = (x + (front - back) / 2 * f[0], z + (front - back) / 2 * f[1])
    hx, hz = x + t["hitch_offset"] * f[0], z + t["hitch_offset"] * f[1]
    y2 = yaw + hitch
    f2 = fwd(y2)
    tail, nose = r["L2"] + r["rear_overhang"], r["front_overhang"]
    c2 = (hx + (nose - tail) / 2 * f2[0], hz + (nose - tail) / 2 * f2[1])
    return [(*c1, yaw, (front + back) / 2, t["width"] / 2), (*c2, y2, (tail + nose) / 2, r["width"] / 2)]


def _axes(rect):
    yaw = rect[2]
    return [fwd(yaw), right(yaw)]


def rect_overlap(a, b):
    """Separating-axis test for two oriented rects (cx, cz, yaw, hl, hw)."""
    ca, cb = rect_corners(*a), rect_corners(*b)
    for ax in _axes(a) + _axes(b):
        pa = [p[0] * ax[0] + p[1] * ax[1] for p in ca]
        pb = [p[0] * ax[0] + p[1] * ax[1] for p in cb]
        if max(pa) < min(pb) or max(pb) < min(pa):
            return False
    return True


def point_rect_distance(px, pz, rect):
    cx, cz, yaw, hl, hw = rect
    f, r = fwd(yaw), right(yaw)
    dx, dz = px - cx, pz - cz
    a = max(abs(dx * f[0] + dz * f[1]) - hl, 0.0)
    b = max(abs(dx * r[0] + dz * r[1]) - hw, 0.0)
    return math.hypot(a, b)


def obstacle_hits(ob, rect, margin=0.0):
    if ob["type"] == "circle":
        return point_rect_distance(*ob["center"], rect) < ob["radius"] + margin
    grown = (ob["center"][0], ob["center"][1], ob["yaw"], ob["half_length"] + margin, ob["half_width"] + margin)
    return rect_overlap(grown, rect)


def dist_to_polygon(pt, poly):
    if point_in_polygon(pt, poly):
        return 0.0
    best = math.inf
    for a, b in zip(poly, poly[1:] + poly[:1]):
        ex, ez = b[0] - a[0], b[1] - a[1]
        L2 = ex * ex + ez * ez
        t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((pt[0] - a[0]) * ex + (pt[1] - a[1]) * ez) / L2))
        best = min(best, math.hypot(pt[0] - a[0] - t * ex, pt[1] - a[1] - t * ez))
    return best


def to_scenario(ob, origin):
    """World obstacle schema -> scenario frame (inverse of lofisim.scenario.obstacle_to_world)."""
    out = dict(ob)
    out["center"] = list(world_to_frame(origin, *ob["center"]))
    if ob["type"] == "rect":
        out["yaw"] = wrap(ob["yaw"] - origin[2])
    return out


# ---- start pose ---------------------------------------------------------------------------------------------
def start_candidates(base):
    """Base start relative to the box, its mirror across the box axis, and nearer/farther variants."""
    box, st = base["box"], base["start"]
    u, d = box_frame(box, *st["tractor_rear_axle"])
    rel = wrap(st["tractor_yaw"] - box["into_yaw"])
    out = []
    for scale in (1.0, 0.8, 1.2):
        for mirror in (1, -1):
            uu, dd = u * scale * mirror, d * scale
            x, z = box_point(box, uu, dd)
            out.append({"tractor_rear_axle": [round(x, 4), round(z, 4)],
                        "tractor_yaw": float(wrap(box["into_yaw"] + rel * mirror)),
                        "hitch": 0.0, "variant": f"{'base' if mirror == 1 else 'mirrored'} x{scale:g}"})
    return out


def start_ok(spec, st, obstacles, margin=0.5):
    rects = rig_rects(spec, *st["tractor_rear_axle"], st["tractor_yaw"], st.get("hitch", 0.0))
    yard = spec["yard"]["polygon"]
    for rc in rects:
        if not all(point_in_polygon(p, yard) for p in rect_corners(*rc)):
            return False, "outside the yard"
        for ob in obstacles:
            if obstacle_hits(ob, rc, margin):
                return False, f"hits obstacle at {[round(v, 1) for v in ob['center']]}"
    return True, "ok"


# ---- spec ---------------------------------------------------------------------------------------------------
def grow_rect(poly, pts):
    xs = [p[0] for p in poly] + [p[0] for p in pts]
    zs = [p[1] for p in poly] + [p[1] for p in pts]
    return [[min(xs), min(zs)], [max(xs), min(zs)], [max(xs), max(zs)], [min(xs), max(zs)]]


def mirror_point(box, p, side):
    if side == 1:
        return [p[0], p[1]]
    u, d = box_frame(box, *p)
    return box_point(box, -u, d)


def layout_side(base, spec, ex, origin, opening_w, side, clip_to_lot, obstacle_margin, max_obstacles, start_mode,
                truck_pose, drivable=None, soft=()):
    """Yard, obstacles and start for one layout side (1 = base, -1 = mirrored across the box axis). drivable: a
    world polygon (ats_map.drivable: lot + roads reaching it) used as the yard instead of the base rectangle."""
    box = spec["box"]
    w, D = box["width"], box["depth"]
    notes = []
    margin = 2.0
    box_pts = [box_point(box, u, d) for u in (-w / 2 - margin, w / 2 + margin) for d in (-margin, D + margin)]
    yard = grow_rect([mirror_point(box, p, side) for p in base["yard"]["polygon"]], box_pts)
    lot = None
    if drivable:
        yard = [list(world_to_frame(origin, *p)) for p in drivable]
        notes.append(f"yard = drivable region (roads + paved areas, {len(drivable)} corners)")
        clip_to_lot = False
    if clip_to_lot:
        for a in ex.areas:
            if a.kind in ("road", "light") and point_in_polygon(opening_w, a.polygon) and (
                    lot is None or abs(polygon_area(a.polygon)) > abs(polygon_area(lot.polygon))):
                lot = a
    if lot is not None:
        lot_s = [world_to_frame(origin, *p) for p in lot.polygon]
        clipped = clip_polygon(lot_s, yard)
        if len(clipped) >= 3 and abs(polygon_area(clipped)) > 0.2 * abs(polygon_area(yard)):
            yard = clipped
            notes.append(f"yard clipped to the paved {lot.kind} area of {lot.source}")
        else:
            notes.append(f"paved area of {lot.source} too small to clip the yard; kept the rectangle")
    yard = [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in yard]
    yard_w = [frame_to_world(origin, *p) for p in yard]
    obs_w = [o for o in ex.obstacles if dist_to_polygon(o.center, yard_w) <= o.reach() + obstacle_margin]
    ocx, ocz = frame_to_world(origin, *box_point(box, 0, D / 2))
    obs_w.sort(key=lambda o: math.hypot(o.center[0] - ocx, o.center[1] - ocz))
    if len(obs_w) > max_obstacles:
        notes.append(f"kept the {max_obstacles} obstacles nearest the box of {len(obs_w)}")
        obs_w = obs_w[:max_obstacles]
    world_schema = [o.schema() for o in obs_w]
    scen_schema = [{k: (round(v, 4) if isinstance(v, float) else [round(c, 4) for c in v] if isinstance(v, list)
                        else v) for k, v in to_scenario(o, origin).items()} for o in world_schema]
    inside = [o for o in obs_w if point_in_polygon(o.center, yard_w)]
    area = sum(math.pi * o.radius ** 2 if o.type == "circle" else 4 * o.half_length * o.half_width for o in inside)
    cands = [c for c in start_candidates(base) if (c["variant"].startswith("base")) == (side == 1)]
    if truck_pose is not None and start_mode in ("truck", "auto"):
        tx, tz, tyaw = truck_pose
        sx, sz = world_to_frame(origin, tx, tz)
        cands = [{"tractor_rear_axle": [round(sx, 4), round(sz, 4)], "tractor_yaw": float(wrap(tyaw - origin[2])),
                  "hitch": 0.0, "variant": "truck pose (telemetry)"}] + cands
    if start_mode == "base":
        cands = cands[:1]
    probe = dict(spec, yard={"polygon": yard})
    chosen, tried = None, []
    if soft:
        from ats_map.kinds import is_soft
        hard_schema = [o for o in scen_schema if not is_soft(o, soft)]
    else:
        hard_schema = scen_schema
    for st in cands:
        ok, why = start_ok(probe, st, hard_schema)
        tried.append(f"{st['variant']}: {why}")
        if ok:
            chosen = st
            break
    return {"side": side, "yard": yard, "obs_w": obs_w, "world_schema": world_schema, "scen_schema": scen_schema,
            "obstacle_area": area, "start": chosen or cands[0], "start_ok": chosen is not None, "tried": tried,
            "notes": notes}


def build_spec(base, ex, slot_index, name, stamp, game_version="", lesson_label=None, obstacle_frame="world",
               obstacle_margin=5.0, max_obstacles=400, clip_to_lot=True, start_mode="auto", truck_pose=None,
               slot_length=None, slot_width=None, notes=(), opening="auto", drivable=None, soft=()):
    slot = copy.deepcopy(ex.slots[slot_index])
    if slot.nominal_size:
        if slot_length:
            slot.length = slot_length
        if slot_width:
            slot.width = slot_width
    spec = copy.deepcopy(base)
    b0 = base["box"]
    box = spec["box"]
    w0, d0 = b0["width"], b0["depth"]
    w, D = round(slot.width, 3), round(slot.length, 3)
    box["width"], box["depth"] = w, D
    spec["cones"]["positions"] = [[round(v, 4) for v in box_point(box, u * w / w0, d * D / d0)]
                                  for u, d in (box_frame(b0, *c) for c in base["cones"]["positions"])]
    c3 = spec["checkpoints"]["C3"]
    c3["min_depth"] = round(max(D - (d0 - base["checkpoints"]["C3"]["min_depth"]), 0.5), 3)
    end = free_end(slot, ex.obstacles) if opening == "auto" else opening
    opening_w, into_w = slot_box(slot, end)
    origin = origin_for_box(b0, opening_w, into_w)
    spec["world_origin"] = {"x": float(origin[0]), "z": float(origin[1]), "yaw": float(origin[2])}
    msgs = list(notes)

    # Layout side: the base yard and start (driver's side, as trained), or both mirrored across the box axis.
    sides = [layout_side(base, spec, ex, origin, opening_w, side, clip_to_lot, obstacle_margin, max_obstacles,
                         start_mode, truck_pose, drivable, soft) for side in (1, -1)]
    feasible = [L for L in sides if L["start_ok"]]
    pick = feasible[0] if feasible else min(sides, key=lambda L: L["obstacle_area"])
    msgs += pick["notes"]
    if pick["side"] == -1:
        msgs.append("layout mirrored (box on the other side of the start): the base side "
                    + ("had no collision-free start" if feasible else "was more obstructed"))
    if not pick["start_ok"]:
        msgs.append("no collision-free start candidate: kept " + pick["start"]["variant"] + " ("
                    + "; ".join(pick["tried"]) + ")")
    spec["yard"]["polygon"] = pick["yard"]
    obs_w, world_schema, scen_schema = pick["obs_w"], pick["world_schema"], pick["scen_schema"]
    box_rect = (*box_point(box, 0, D / 2), box["into_yaw"], D / 2, w / 2)
    in_box = [o for o, sc in zip(obs_w, scen_schema) if obstacle_hits(sc, box_rect)]
    if in_box:
        msgs.append(f"{len(in_box)} obstacle(s) overlap the box: "
                    + ", ".join(sorted({o.label for o in in_box}))[:300])
    chosen = dict(pick["start"])
    variant = chosen.pop("variant")
    spec["start"] = chosen
    spec["start"]["hitch"] = 0.0

    if obstacle_frame == "scenario":
        spec["obstacles"] = scen_schema
        spec.pop("obstacles_world", None)
    else:
        spec["obstacles_world"] = world_schema
        spec.pop("obstacles", None)
    if soft:  # soft course markers (cones): scored as encroachments (ats_bridge.scorer), not planned around
        from ats_map.kinds import is_soft
        key = "obstacles" if obstacle_frame == "scenario" else "obstacles_world"
        hard = [o for o in spec[key] if not is_soft(o, soft)]
        spec["soft_" + key] = [o for o in spec[key] if is_soft(o, soft)]
        spec[key] = hard
        if spec["soft_" + key]:
            msgs.append(f"{len(spec['soft_' + key])} soft course markers ({', '.join(soft)}) in soft_{key}: "
                        "touching one is an encroachment, the planners ignore them")

    def world(p):
        return [round(v, 3) for v in frame_to_world(origin, *p)]

    st = spec["start"]
    by_source = {}
    for o in obs_w:
        key = o.source.split(" ")[0] + ":" + o.label.split(" ")[0].split(".")[0]
        by_source[key] = by_source.get(key, 0) + 1
    spec["name"] = name
    spec["status"] = "map"
    spec["map_source"] = {
        "base": base["name"], "base_version": base.get("version"), "generated_at": stamp,
        "game_version": game_version, "map": ex.map_name, "lesson": lesson_label,
        "query": {"at": [round(ex.at[0], 3), round(ex.at[1], 3)], "radius": ex.radius},
        "slot": {"index": slot_index, "kind": slot.kind, "source": slot.source,
                 "center": [round(v, 3) for v in slot.center], "parked_yaw": round(slot.yaw, 5),
                 "length": round(slot.length, 3), "width": round(slot.width, 3),
                 "size": "nominal (spawn point has no size)" if slot.nominal_size else "from the game outline",
                 "opening_end": end,
                 "polygon": [[round(v, 3) for v in p] for p in (slot.polygon or slot.corners())]},
        "box_world": {"opening": [round(v, 3) for v in opening_w], "into_yaw": round(into_w, 5),
                      "corners": [world(box_point(box, u, d)) for u, d in
                                  ((-w / 2, 0), (w / 2, 0), (w / 2, D), (-w / 2, D))]},
        "yard_world": [world(p) for p in spec["yard"]["polygon"]],
        "cones_world": [world(p) for p in spec["cones"]["positions"]],
        "start_world": {"tractor_rear_axle": world(st["tractor_rear_axle"]),
                        "tractor_yaw": round(wrap(st["tractor_yaw"] + origin[2]), 5), "variant": variant},
        "obstacles": {"count": len(obs_w), "frame": obstacle_frame, "by_source": by_source},
        "candidate_slots": [{"index": i, "kind": s.kind, "center": [round(v, 2) for v in s.center],
                             "parked_yaw": round(s.yaw, 4), "length": round(s.length, 2),
                             "width": round(s.width, 2), "source": s.source,
                             "distance": round(math.hypot(s.center[0] - ex.at[0], s.center[1] - ex.at[1]), 1)}
                            for i, s in enumerate(ex.slots)],
        "counts": ex.counts,
        "notes": msgs + ex.notes[:20],
        "caveats": "Slots, obstacles and areas come from the game's map/prefab/model files (ats_map). Spawn-point "
                   "slots have nominal sizes; prefab-embedded buildings are approximated by map polygons; painted "
                   "lines are not in the data. Cones are virtual, on the box side lines. Rig = base calibrated rig.",
    }
    return spec, msgs


def preview_scenario(ex, spec, slot_index, path):
    from ats_map.preview import draw
    o = spec["world_origin"]
    origin = (o["x"], o["z"], o["yaw"])
    box = spec["box"]
    w, D = box["width"], box["depth"]
    box_poly = [frame_to_world(origin, *box_point(box, u, d)) for u, d in ((-w / 2, 0), (w / 2, 0), (w / 2, D),
                                                                         (-w / 2, D))]
    yard = [frame_to_world(origin, *p) for p in spec["yard"]["polygon"]]
    st = spec["start"]
    sx, sz = frame_to_world(origin, *st["tractor_rear_axle"])
    title = (f"{spec['name']}\n{ex.map_name}: slot {slot_index} ({ex.slots[slot_index].kind}) of {len(ex.slots)}, "
             f"{spec['map_source']['obstacles']['count']} obstacles in yard")
    return draw(ex, path, title=title, chosen=slot_index, scenario=(yard, box_poly, (sx, sz, st["tractor_yaw"]
                                                                                     + o["yaw"])))


def choose_slot(ex, how):
    if not ex.slots:
        raise ScenarioError("no parking/docking slot found within the radius (try a larger --radius, or "
                            "--lesson / --map for the academy)")
    if how == "nearest":
        x, z = ex.at
        return min(range(len(ex.slots)), key=lambda i: math.hypot(ex.slots[i].center[0] - x,
                                                                   ex.slots[i].center[1] - z))
    i = int(how)
    if not 0 <= i < len(ex.slots):
        raise ScenarioError(f"--slot {i}: only {len(ex.slots)} slots")
    return i


def game_version(fs):
    try:
        text = fs.read("version.sii").decode("utf-8", "replace")
    except FileNotFoundError:
        return ""
    for line in text.splitlines():
        if line.strip().startswith("version:"):
            return line.split(":", 1)[1].strip().strip('"')
    return ""


def telemetry_pose(timeout=5.0):
    """(x, z, yaw) of the truck from one telemetry frame (read-only, through the hub if it runs)."""
    from ats_bridge.client import stream
    from ats_bridge.recorder import flatten
    t0 = time.monotonic()
    for m in stream(retry=False):
        if m.get("t") == "frame":
            row = flatten(m)
            x, z = row.get("truck.world.placement.x"), row.get("truck.world.placement.z")
            if x is not None and z is not None:
                return float(x), float(z), float(row.get("truck.world.placement.yaw") or 0.0)
        if time.monotonic() - t0 > timeout:
            break
    raise ScenarioError("no truck pose in telemetry (is ATS running with the plugin?)")


def parse_xz(s):
    try:
        x, z = (float(v) for v in s.split(","))
    except ValueError as e:
        raise argparse.ArgumentTypeError("expected X,Z") from e
    return x, z


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m ats_map.scenario", description=__doc__.split("\n\n")[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--at", type=parse_xz, help="world X,Z (telemetry truck.world.placement x and z)")
    src.add_argument("--from-telemetry", action="store_true", help="use the truck's current position (read-only)")
    ap.add_argument("--map", default=None, help="map under map/ (usa, academy/midwest_town); default usa, or the "
                                                "lesson's map")
    ap.add_argument("--lesson", default=None, help="Driving Academy lesson (e.g. training_course = Factory Frenzy)")
    ap.add_argument("--radius", type=float, default=120.0)
    ap.add_argument("--slot", default="nearest", help="nearest (to --at) or an index from --list")
    ap.add_argument("--base", type=Path, default=BASE)
    ap.add_argument("--out", type=Path, default=None, help="output YAML (default scenarios/<base>_map_<stamp>.yaml)")
    ap.add_argument("--list", action="store_true", help="print the slots and exit")
    ap.add_argument("--game-dir", type=Path, default=None)
    ap.add_argument("--obstacle-frame", choices=("world", "scenario"), default="world")
    ap.add_argument("--obstacle-margin", type=float, default=5.0)
    ap.add_argument("--max-obstacles", type=int, default=400)
    ap.add_argument("--no-curves", action="store_true", help="skip curve items (fences, walls, tree lines)")
    ap.add_argument("--no-lot-clip", action="store_true", help="keep the yard rectangle (do not clip to the lot)")
    ap.add_argument("--start", choices=("auto", "base", "truck"), default="auto")
    ap.add_argument("--opening", choices=("auto", "front", "rear"), default="auto",
                    help="slot end to back in from (auto: docks front, painted slots the freer end)")
    ap.add_argument("--slot-length", type=float, default=None, help="length for spawn-point slots (default 18)")
    ap.add_argument("--slot-width", type=float, default=None, help="width for spawn-point slots (default 3.7)")
    ap.add_argument("--check", action="store_true",
                    help="also print deploy.bay's check against the expert's training distribution")
    a = ap.parse_args(argv)

    game_dir = a.game_dir or default_game_dir()
    if game_dir is None:
        print("ATS install not found: pass --game-dir or set CDL_ATS_DIR", file=sys.stderr)
        return 2
    fs = FileSystem.from_game_dir(game_dir)
    lesson_label, map_name = None, a.map
    if a.lesson:
        les = find_lesson(fs, a.lesson)
        lesson_label = f"{les.unit} ({lesson_title(fs, les)})"
        map_name = map_name or map_name_of(les.map_path)
    map_name = map_name or "usa"
    truck_pose = None
    if a.from_telemetry:
        truck_pose = telemetry_pose()
        x, z = truck_pose[:2]
        print(f"truck at world ({x:.2f}, {z:.2f}), yaw {truck_pose[2]:.3f}")
    else:
        x, z = a.at
    ex = Extractor(fs).extract(x, z, a.radius, map_name, a.lesson, curves=not a.no_curves)
    print(f"{map_name}{' / ' + lesson_label if lesson_label else ''} at ({x:.1f}, {z:.1f}) r={a.radius:g}: "
          f"{len(ex.slots)} slots, {len(ex.obstacles)} obstacles, {len(ex.areas)} areas")
    for i, s in enumerate(ex.slots):
        print(f"  [{i}] {s.kind:16s} centre ({s.center[0]:9.2f}, {s.center[1]:9.2f}) parked yaw {s.yaw:+.3f} "
              f"{s.length:.1f} x {s.width:.1f} m{' (nominal)' if s.nominal_size else ''}  "
              f"d={math.hypot(s.center[0] - x, s.center[1] - z):.0f} m  {s.source}")
    for n in ex.notes[:10]:
        print("  note:", n)
    if a.list:
        return 0
    try:
        idx = choose_slot(ex, a.slot)
    except ScenarioError as e:
        print(e, file=sys.stderr)
        return 1
    base = yaml.safe_load(Path(a.base).read_text())
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out = a.out or ROOT / "scenarios" / f"{base['name']}_map_{stamp}.yaml"
    if out.exists():
        print(f"{out} exists: refusing to overwrite", file=sys.stderr)
        return 1
    spec, msgs = build_spec(base, ex, idx, out.stem, stamp, game_version(fs), lesson_label, a.obstacle_frame,
                            a.obstacle_margin, a.max_obstacles, not a.no_lot_clip, a.start, truck_pose,
                            a.slot_length, a.slot_width, opening=a.opening)
    out.parent.mkdir(parents=True, exist_ok=True)
    head = (f"# Map-derived scenario from {base['name']} by ats_map.scenario (slot {idx}: {ex.slots[idx].kind}, "
            f"{ex.slots[idx].source}). Geometry comes from the game files: regenerate rather than edit.\n")
    out.write_text(head + yaml.safe_dump(spec, sort_keys=False))
    png = preview_scenario(ex, spec, idx, out.with_suffix(".png"))
    print(f"slot {idx} -> {out}\npreview {png}")
    for m in msgs:
        print("  note:", m)
    if a.check:
        from deploy.bay import report, transfer_check
        report(transfer_check(spec))
    return 0


if __name__ == "__main__":
    sys.exit(main())
