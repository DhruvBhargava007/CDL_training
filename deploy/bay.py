"""Real painted bay: capture its geometry from telemetry (read-only) and write an anchored scenario for it.

    uv run python -m deploy.bay capture [--mode corners|centreline] [--scenario scenarios/alley_dock_v1_vnl56.yaml]
    uv run python -m deploy.bay from-log LOG.parquet [--mark T:e ...]     same, offline, from a recorded log
    uv run python -m deploy.bay check scenarios/<any>.yaml                 transfer verdict for an existing spec

Nothing is ever sent to the game: telemetry only, through ats_bridge.client.stream (the hub on 45892 if it runs).
You drive; at each mark the trailer is stopped and you press Enter (or type a command) in this terminal.

Marks (the reference point is the trailer's REAR CENTRE unless a command ends in l / r: its rear-left / rear-right
corner; footprints use the spec's trailer rear overhang and width, which are not measured, see the YAML rig):
  corners mode (default): stop with the reference point on each of the bay's 4 painted corners: the 2 ENTRANCE
      corners (open end) and the 2 BACK corners, any order within each pair. Fit: least-squares rectangle
      (opening centre, axis, width, depth), residual reported.
  centreline mode: stop with the rear centre on the middle of the entrance line, then on the middle of the back
      line. Width comes from --width (default: the base spec's box width).
  approach (optional, either mode): drive to where you want each attempt to start and mark `s`; C0 is then that
      truck pose. Without it, C0 is the training start pose relative to the box (base spec start), which the
      autopilot drives to before every attempt (reset=drive).
Commands: Enter = next expected mark; e / el / er = entrance mark; b / bl / br = back mark; s = start pose (C0);
u = undo; l = list; w = fit + write; q = quit.

The written spec keeps the base spec's scenario frame (box opening at its usual place, same into_yaw, same
calibrated rig) and sets world_origin so the scenario box lands on the painted bay; deploy.* runners, the scorer
and ats_bridge.livemap use it like a deploy.virtual spec. World-frame copies of the box, yard, cones and C0..C3
are in the `bay` section. The geometry is checked against the expert's training distribution (rl/adapter.py
start_noise, rl/rigs.py hull, scenarios/alley_dock_v1.yaml layout) and a verdict is printed:
"expert should transfer" or "needs retraining for this layout". Confirm in lofisim with
    uv run python -m rl.expert.evaluate --scenario <written yaml> --expert data/models/deploy/expert.ts --n 256
"""
import argparse
import copy
import math
import sys
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import yaml

from ats_bridge.geometry import local_to_world, rig_params, wrap
from ats_bridge.scorer import Body, Rig, load_scenario, to_local

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "scenarios/alley_dock_v1_vnl56.yaml"
ROLES = {"e": "entrance", "b": "back", "s": "start"}
POINTS = {"": "centre", "l": "left", "r": "right"}
MAX_MARK_SPEED = 0.15  # m/s
LOG_COLS = ("seq", "wall_us", "sim_us", "paused_sim_us", "timer_restart", "paused", "truck.speed",
            "truck.displayed.gear", "truck.engine.gear", "truck.brake.parking", "trailer.connected", "hitch",
            "truck.input.steering", "truck.effective.steering",
            *(f"{b}.world.placement.{k}" for b in ("truck", "trailer") for k in ("x", "y", "z", "yaw")))


class BayError(ValueError):
    pass


# ---- frames -------------------------------------------------------------------------------------------
def fwd(yaw):
    return np.array([-math.sin(yaw), -math.cos(yaw)])


def right(yaw):
    """Local +x (driver's right) of a body with this yaw."""
    return np.array([math.cos(yaw), -math.sin(yaw)])


def yaw_of(v):
    """Yaw whose forward is the direction of v."""
    return math.atan2(-v[0], -v[1])


def box_frame(spec_box, x, z):
    """(u right of the into direction, depth past the opening) of scenario point (x, z)."""
    o, y = np.asarray(spec_box["opening_center"], float), spec_box["into_yaw"]
    d = np.array([x, z]) - o
    return float(d @ right(y)), float(d @ fwd(y))


# ---- marks ---------------------------------------------------------------------------------------------
@dataclass
class Mark:
    role: str  # entrance | back | start
    point: str  # centre | left | right (trailer rear reference point; ignored for start)
    t: float  # s since the first log row (game time)
    x: float  # world position of the reference point (start: tractor rear axle)
    z: float
    truck: tuple  # tractor rear axle x, z, yaw, hitch (world)
    speed: float


def row_time(row, first):
    """Game time (s) of a row relative to the first row; wall clock if the game time is missing."""
    for k in ("paused_sim_us", "wall_us"):
        if row.get(k) is not None and first.get(k) is not None:
            return (row[k] - first[k]) / 1e6
    return 0.0


def mark_from_row(row, configs, spec, role, point="centre", t=0.0):
    from .ats_driver import truck_state
    st = truck_state(row, configs)
    if st is None:
        raise BayError("no truck pose in telemetry")
    truck = (st.x, st.z, st.yaw, st.hitch)
    if role == "start":
        return Mark(role, "centre", t, st.x, st.z, truck, st.v)
    if st.hitch is None or row.get("trailer.connected") is False:
        raise BayError("no trailer attached")
    rig = Rig.build(spec, configs)
    q = [row.get(f"trailer.world.placement.{k}") for k in ("x", "z", "yaw")]
    if None in q:
        raise BayError("no trailer pose in telemetry")
    body = Body(*q, rig.trailer_front, rig.trailer_rear, rig.trailer_half)
    lx = {"centre": 0.0, "left": -rig.trailer_half, "right": rig.trailer_half}[point]
    x, z = body.point(lx, rig.trailer_rear)
    return Mark(role, point, t, x, z, truck, st.v)


# ---- rectangle fit ---------------------------------------------------------------------------------------
def _solve(marks, psi, mode, width):
    """Linear least squares for fixed axis yaw psi. Returns (params ox, oz, depth, width, residuals (K, 2))."""
    i, r = fwd(psi), right(psi)
    pts = np.array([[m.x, m.z] for m in marks])
    rows, ys = [], []
    for k, m in enumerate(marks):
        a = 1.0 if m.role == "back" else 0.0
        if mode == "centreline":
            b = 0.0
        else:
            same = pts[[j for j, q in enumerate(marks) if q.role == m.role]]
            ref = same.mean(0) if len(same) > 1 else pts.mean(0)
            b = 1.0 if (pts[k] - ref) @ r >= 0 else -1.0
        for c in range(2):
            rows.append([c == 0, c == 1, a * i[c], b * r[c] / 2])
            ys.append(pts[k, c])
    A, y = np.array(rows, float), np.array(ys)
    if mode == "centreline":
        sol, *_ = np.linalg.lstsq(A[:, :3], y, rcond=None)
        sol = np.append(sol, width)
    else:
        sol, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = (y - A @ sol).reshape(-1, 2)
    return sol, res


def fit_bay(marks, mode="corners", width=None):
    """Bay rectangle from entrance/back marks. Returns dict with world opening centre, into yaw (from the entrance
    towards the back), width, depth, corners and residuals (m)."""
    ms = [m for m in marks if m.role in ("entrance", "back")]
    ne, nb = sum(m.role == "entrance" for m in ms), sum(m.role == "back" for m in ms)
    if mode not in ("corners", "centreline"):
        raise BayError(f"unknown mode {mode!r}")
    if ne < 1 or nb < 1:
        raise BayError(f"need entrance and back marks (have {ne} entrance, {nb} back)")
    if mode == "corners" and (ne + nb < 3 or max(ne, nb) < 2):
        raise BayError("corners mode needs 2 entrance and 2 back corners (at least 3 points, one full pair)")
    if mode == "centreline" and width is None:
        raise BayError("centreline mode needs a width")
    pe = np.mean([[m.x, m.z] for m in ms if m.role == "entrance"], 0)
    pb = np.mean([[m.x, m.z] for m in ms if m.role == "back"], 0)
    guess = yaw_of(pb - pe)

    def cost(psi):
        sol, res = _solve(ms, psi, mode, width)
        return float((res ** 2).sum()) + (1e6 if sol[2] <= 0 else 0.0)

    grid = guess + np.radians(np.linspace(-30, 30, 241))
    best = min(grid, key=cost)
    lo, hi = best - np.radians(0.25), best + np.radians(0.25)
    g = (math.sqrt(5) - 1) / 2
    for _ in range(60):  # golden section
        a, b = hi - g * (hi - lo), lo + g * (hi - lo)
        if cost(a) < cost(b):
            hi = b
        else:
            lo = a
    psi = float(wrap(float(lo + hi) / 2))
    sol, res = _solve(ms, psi, mode, width)
    ox, oz, depth, w = (float(v) for v in sol)
    if depth <= 0 or w <= 0:
        raise BayError(f"fit failed (depth {depth:.2f} m, width {w:.2f} m): check the mark roles")
    o, i, r = np.array([ox, oz]), fwd(psi), right(psi)
    corners = [o - r * w / 2, o + r * w / 2, o + i * depth + r * w / 2, o + i * depth - r * w / 2]
    d = np.linalg.norm(res, axis=1)
    return {"mode": mode, "opening_world": [ox, oz], "into_yaw_world": psi, "width": w, "depth": depth,
            "corners_world": [[float(c[0]), float(c[1])] for c in corners],
            "residual_rms_m": float(math.sqrt((d ** 2).mean())), "residual_max_m": float(d.max()),
            "residuals_m": [float(v) for v in d], "n_marks": len(ms)}


# ---- spec --------------------------------------------------------------------------------------------------
def origin_for_box(base_box, opening_world, into_yaw_world):
    """world_origin (x, z, yaw) mapping the base spec's box (scenario frame) onto the measured bay."""
    oyaw = float(wrap(float(into_yaw_world) - base_box["into_yaw"]))
    bx, bz = base_box["opening_center"]
    wx, wz = local_to_world(0.0, 0.0, oyaw, bx, bz)
    return float(opening_world[0] - wx), float(opening_world[1] - wz), oyaw


def _box_point(box, u, d):
    p = np.asarray(box["opening_center"], float) + u * right(box["into_yaw"]) + d * fwd(box["into_yaw"])
    return [round(float(p[0]), 4), round(float(p[1]), 4)]


def _fit_yard(spec, margin=2.0):
    """Grow an axis-aligned rectangular yard so the box (plus margin) fits inside. Returns a note or None."""
    poly = spec["yard"]["polygon"]
    xs, zs = [p[0] for p in poly], [p[1] for p in poly]
    rect = len(poly) == 4 and len(set(xs)) == 2 and len(set(zs)) == 2
    b = spec["box"]
    pts = [_box_point(b, u, d) for u in (-b["width"] / 2 - margin, b["width"] / 2 + margin)
           for d in (-margin, b["depth"] + margin)]
    lo = [min(min(xs), *(p[0] for p in pts)), min(min(zs), *(p[1] for p in pts))]
    hi = [max(max(xs), *(p[0] for p in pts)), max(max(zs), *(p[1] for p in pts))]
    if [lo, hi] == [[min(xs), min(zs)], [max(xs), max(zs)]]:
        return None
    if not rect:
        return "box extends past the (non-rectangular) yard polygon: check the yard"
    spec["yard"]["polygon"] = [[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]]
    return "yard polygon grown to contain the box"


def bay_spec(base, fit, stamp, start=None, configs=None, marks=(), checks=None):
    """New spec: the base spec with the bay's width/depth (cones and C3 depth scaled), world_origin on the bay.
    start: Mark of the approach pose (C0 = that truck pose), or None for the base start."""
    spec = copy.deepcopy(base)
    b0, box = base["box"], spec["box"]
    w0, d0 = b0["width"], b0["depth"]
    w, D = round(fit["width"], 3), round(fit["depth"], 3)
    box["width"], box["depth"] = w, D
    spec["cones"]["positions"] = [_box_point(box, u * w / w0, d * D / d0) for u, d in
                                  (box_frame(b0, *c) for c in base["cones"]["positions"])]
    c3 = spec["checkpoints"]["C3"]
    c3["min_depth"] = round(max(D - (d0 - base["checkpoints"]["C3"]["min_depth"]), 0.5), 3)
    notes = [n for n in [_fit_yard(spec)] if n]
    origin = origin_for_box(b0, fit["opening_world"], fit["into_yaw_world"])
    spec["world_origin"] = {"x": float(origin[0]), "z": float(origin[1]), "yaw": float(origin[2])}
    if start is not None:
        x, z, yaw, hitch = start.truck
        sx, sz = to_local(*origin, x, z)
        spec["start"] = {"tractor_rear_axle": [round(sx, 4), round(sz, 4)], "tractor_yaw": float(wrap(yaw - origin[2])),
                         "hitch": float(hitch or 0.0)}
    spec["name"] = f"{base['name']}_bay_{stamp}"
    spec["status"] = "bay"

    def world(p):
        return [round(v, 3) for v in local_to_world(*origin, *p)]

    st = spec["start"]
    into_w = wrap(box["into_yaw"] + origin[2])
    ids = {}
    for k in ("truck", "trailer.0"):
        if configs and (configs.get(k) or {}).get("id"):
            ids[k] = configs[k]["id"]
    raw = None
    if configs:
        try:
            raw = {k: round(v, 4) for k, v in rig_params(configs).items() if k in ("L1", "hitch_offset", "L2")}
        except (KeyError, ValueError):
            pass
    spec["bay"] = {
        "base": base["name"], "base_version": base.get("version"), "captured_at": stamp, "mode": fit["mode"],
        "fit": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in fit.items()},
        "marks": [{**asdict(m), "truck": [None if v is None else round(v, 4) for v in m.truck]} for m in marks],
        "box_world": {"opening": world(box["opening_center"]), "into_yaw": round(into_w, 5),
                      "corners": [world(_box_point(box, u, d)) for u, d in
                                  ((-w / 2, 0), (w / 2, 0), (w / 2, D), (-w / 2, D))]},
        "yard_world": [world(p) for p in spec["yard"]["polygon"]],
        "cones_world": [world(p) for p in spec["cones"]["positions"]],
        "checkpoints_world": {
            "C0": {"tractor_rear_axle": world(st["tractor_rear_axle"]),
                   "tractor_yaw": round(wrap(st["tractor_yaw"] + origin[2]), 5), "hitch": st["hitch"],
                   "source": "approach mark" if start is not None else "base start relative to the box"},
            "C1": {"trailer_swing_rad": spec["checkpoints"]["C1"]["min_yaw_change"],
                   "towards_trailer_yaw": round(wrap(into_w + math.pi), 5)},
            "C2": {"opening_line": [world(_box_point(box, -w / 2, 0)), world(_box_point(box, w / 2, 0))],
                   "min_depth": spec["checkpoints"]["C2"]["min_depth"]},
            "C3": {"trailer_rear_target": world(_box_point(box, 0.0, c3["min_depth"])),
                   "trailer_yaw": round(wrap(into_w + math.pi), 5), "min_depth": c3["min_depth"],
                   "max_lateral": c3["max_lateral"]},
        },
        "rig_ids": ids, "config_rig": raw,
        "note": "rig = the base spec's calibrated values (not raw config); overhangs/widths not measured. "
                "Cones are virtual, on the painted side lines. " + " ".join(notes),
    }
    if checks is not None:
        spec["bay"]["transfer"] = checks
    return plain(spec)


def plain(x):
    """numpy scalars / tuples -> plain YAML types."""
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [plain(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    return x


def write_spec(spec, out_dir=ROOT / "scenarios") -> Path:
    path = Path(out_dir) / f"{spec['name']}.yaml"
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    head = (f"# Real-bay scenario derived from {spec['bay']['base']} by deploy.bay ({spec['bay']['mode']} marks). "
            "Do not edit geometry here: re-capture.\n")
    path.write_text(head + yaml.safe_dump(spec, sort_keys=False))
    return path


# ---- training-distribution check ------------------------------------------------------------------------------
def training_reference():
    """(training spec, start_noise (pos m, yaw rad, hitch rad), rig hull) of the deployed expert's training."""
    from lofisim.scenario import DEFAULT
    from rl.adapter import DockAdapter
    from rl.rigs import HULL
    ad = DockAdapter(1, rigs=True)
    return load_scenario(DEFAULT), tuple(ad.env.start_noise), HULL


def start_in_box(spec):
    """(u, depth, heading of the tractor relative to into_yaw, hitch, box side seen from the cab: +1 left)."""
    st, box = spec["start"], spec["box"]
    u, d = box_frame(box, *st["tractor_rear_axle"])
    rel = wrap(st["tractor_yaw"] - box["into_yaw"])
    o = np.asarray(box["opening_center"], float) - np.asarray(st["tractor_rear_axle"], float)
    side = 1 if float(o @ -right(st["tractor_yaw"])) > 0 else -1
    return u, d, rel, st.get("hitch", 0.0), side


def _status(dev, bound, near=2.0):
    a = abs(dev)
    return "inside" if a <= bound + 1e-9 else "near" if a <= near * bound + 1e-9 else "outside"


def transfer_check(spec, reference=None):
    """Compare a spec with the expert's training distribution. Returns {verdict, ok, checks: [...], bay_angle_deg}."""
    train, noise, hull = reference or training_reference()
    tu, td, trel, th, tside = start_in_box(train)
    u, d, rel, h, side = start_in_box(spec)
    pos, yaw_n, hitch_n = noise[0], noise[1], noise[2]
    checks = []

    def add(name, value, ref, status, note=""):
        checks.append({"check": name, "value": value, "training": ref, "status": status, "note": note})

    add("start u (m, right of the box axis)", round(u, 3), f"{tu:g} +- {pos:g}", _status(u - tu, pos))
    add("start depth (m past the opening)", round(d, 3), f"{td:g} +- {pos:g}", _status(d - td, pos))
    add("start heading vs box axis (deg)", round(math.degrees(rel), 2),
        f"{math.degrees(trel):g} +- {math.degrees(yaw_n):.1f}", _status(wrap(rel - trel), yaw_n))
    add("start hitch (deg)", round(math.degrees(h), 2), f"{math.degrees(th):g} +- {math.degrees(hitch_n):.1f}",
        _status(h - th, hitch_n))
    add("box side seen from the cab", "left (driver)" if side > 0 else "right (blind)",
        "left (driver)" if tside > 0 else "right (blind)", "inside" if side == tside else "outside",
        "mirrored layout: the expert never saw it" if side != tside else "")
    w0, d0 = train["box"]["width"], train["box"]["depth"]
    w, D = spec["box"]["width"], spec["box"]["depth"]
    dw = w - w0
    add("box width (m)", round(w, 3), f"{w0:g}",
        "inside" if -0.1 <= dw <= 0.5 else "near" if -0.4 <= dw <= 1.5 else "outside",
        "narrower than trained: tighter cones" if dw < -0.1 else "")
    add("box depth (m)", round(D, 3), f"{d0:g}", "outside" if D < 12.0 else _status(D - d0, 1.0, 3.0),
        "shorter than the trailer body" if D < 16.2 else "")
    r = spec["rig"]
    vals = {"L1": r["tractor"]["L1"], "hitch_offset": r["tractor"]["hitch_offset"], "L2": r["trailer"]["L2"],
            "max_steer": r["max_steer"]}
    for k, v in vals.items():
        lo, hi = hull[k]
        add(f"rig {k}", v, f"[{lo:g}, {hi:g}]", "inside" if lo <= v <= hi else "outside")
    bad = [c["check"] for c in checks if c["status"] == "outside"]
    edge = [c["check"] for c in checks if c["status"] == "near"]
    verdict = "needs retraining for this layout" if bad else "expert should transfer"
    return {"verdict": verdict, "ok": not bad, "outside": bad, "near": edge, "checks": checks,
            "bay_angle_deg": round(math.degrees(wrap(spec["box"]["into_yaw"] - spec["start"]["tractor_yaw"])), 2),
            "training_bay_angle_deg": round(math.degrees(wrap(train["box"]["into_yaw"] - train["start"]["tractor_yaw"])), 2)}


def report(res, show=print):
    a, ta = res["bay_angle_deg"], res["training_bay_angle_deg"]
    like = abs(abs(a) - 90) <= 15
    show(f"bay axis vs C0 heading: {a:+.1f} deg (training alley dock {ta:+.1f} deg): "
         f"{'90-degree alley-dock-like' if like else 'NOT an alley-dock angle'}")
    show(f"{'check':40s} {'value':>14s}  {'training':>18s}  status")
    for c in res["checks"]:
        show(f"{c['check']:40s} {c['value']!s:>14s}  {c['training']:>18s}  {c['status']}"
             + (f"  ({c['note']})" if c["note"] else ""))
    show(f"VERDICT: {res['verdict']}")
    if res["near"] and res["ok"]:
        show(f"  borderline on: {', '.join(res['near'])}; confirm with the sim check (rl.expert.evaluate --scenario)")
    if not res["ok"]:
        show(f"  outside training on: {', '.join(res['outside'])}")


# ---- workflows ---------------------------------------------------------------------------------------------------
def build(base, marks, mode, width, stamp, configs=None, show=print, reference=None):
    """Fit, build and check the spec (not written)."""
    fit = fit_bay(marks, mode, width if width is not None else base["box"]["width"])
    starts = [m for m in marks if m.role == "start"]
    spec = bay_spec(base, fit, stamp, starts[-1] if starts else None, configs, marks)
    res = transfer_check(spec, reference)
    spec["bay"]["transfer"] = plain({k: res[k] for k in ("verdict", "outside", "near", "bay_angle_deg")})
    show(f"bay: {fit['width']:.2f} m wide, {fit['depth']:.2f} m deep, opening at "
         f"({fit['opening_world'][0]:.2f}, {fit['opening_world'][1]:.2f}), axis yaw "
         f"{math.degrees(fit['into_yaw_world']):.1f} deg; residual rms {fit['residual_rms_m']:.3f} m, "
         f"max {fit['residual_max_m']:.3f} m ({fit['n_marks']} marks)")
    if mode == "corners" and fit["residual_max_m"] > 0.3:
        show("  WARNING: a corner is > 0.3 m off the fitted rectangle; re-mark it")
    rp = spec["bay"]["config_rig"]
    r = spec["rig"]
    if rp and (abs(rp["L1"] - r["tractor"]["L1"]) > 0.15 or abs(rp["L2"] - r["trailer"]["L2"]) > 0.3):
        show(f"  WARNING: config rig {rp} differs from the calibrated spec rig: is this the calibrated truck/trailer?")
    show("C0 (tractor rear axle, world): " + str(spec["bay"]["checkpoints_world"]["C0"]))
    show("yard corners in world x, z (must be open, drivable ground):")
    for p in spec["bay"]["yard_world"]:
        show(f"    {p}")
    report(res, show)
    return spec, res


def parse_mark(s):
    """'T:cmd' (T s since the log start; cmd as in the interactive prompt, e.g. e, el, b, br, s)."""
    t, _, cmd = s.partition(":")
    role, point = parse_cmd(cmd.strip())
    return float(t), role, point


def parse_cmd(cmd):
    if not cmd or cmd[0] not in ROLES or cmd[1:] not in POINTS:
        raise BayError(f"bad mark command {cmd!r} (e, el, er, b, bl, br or s)")
    return ROLES[cmd[0]], POINTS[cmd[1:]]


def marks_from_log(path, spec, marks=None):
    """Marks from a recorded parquet at given times [(t, role, point)], or (marks None) the marks stored in the log
    metadata by `capture`. Returns (marks, configs)."""
    from ats_bridge.recorder import load
    t, meta = load(path)
    configs = meta["configs"]
    rows = t.to_pylist()
    if not rows:
        raise BayError(f"{path}: empty log")
    if marks is None:
        stored = (meta.get("attempt") or {}).get("marks")
        if not stored:
            raise BayError(f"{path}: no marks given and none stored in the log")
        marks = [(m["t"], m["role"], m["point"]) for m in stored]
    first = rows[0]
    times = np.array([row_time(r, first) for r in rows])
    out = []
    for tm, role, point in marks:
        k = int(np.searchsorted(times, tm - 1e-6))
        if k >= len(rows):
            raise BayError(f"mark at {tm} s is after the end of the log ({times[-1]:.1f} s)")
        out.append(mark_from_row(rows[k], configs, spec, role, point, float(times[k])))
    return out, configs


class Live:
    """Read-only telemetry reader (a thread): latest row, configs, and a compact log for --from-log replays."""

    def __init__(self, messages=None):
        self.messages = messages
        self.lock = threading.Lock()
        self.hello, self.configs, self.row, self.first, self.rows, self.closed = {}, {}, None, None, [], False

    def start(self):
        threading.Thread(target=self._run, daemon=True).start()
        return self

    def _run(self):
        from ats_bridge.client import stream
        from ats_bridge.recorder import flatten
        try:
            for m in (self.messages if self.messages is not None else stream()):
                with self.lock:
                    if m["t"] == "hello":
                        self.hello = m
                    elif m["t"] == "config":
                        self.configs[m["id"]] = m["attrs"]
                    elif m["t"] == "frame":
                        row = flatten(m)
                        self.row = row
                        self.first = self.first or row
                        self.rows.append({k: row.get(k) for k in LOG_COLS})
        finally:
            self.closed = True

    def snapshot(self):
        with self.lock:
            return self.row, dict(self.configs), self.first


def capture(base, mode, width, out, stamp, live, ask=input, show=print, log_dir=ROOT / "data/bay", reference=None):
    """Interactive marking. Returns the written path or None."""
    plan = ["e", "e", "b", "b"] if mode == "corners" else ["e", "b"]
    show(__doc__.split("Marks (")[0].strip().splitlines()[0])
    show(f"mode {mode}: mark {' '.join(plan)} (+ optional s for the start pose). Enter = next expected mark; "
         "e/el/er, b/bl/br, s, u = undo, l = list, w = write, q = quit")
    end = time.monotonic() + 10
    while live.snapshot()[0] is None and time.monotonic() < end:
        time.sleep(0.05)
    if live.snapshot()[0] is None:
        raise BayError("no telemetry (ATS running with the plugin? hub or plugin free?)")
    marks = []
    while True:
        todo = [c for c in plan if sum(ROLES[c] == m.role for m in marks) < plan.count(c)]
        hint = f"next {todo[0]}" if todo else "all marked: Enter or w writes"
        try:
            cmd = ask(f"[{len(marks)} marks, {hint}] > ").strip().lower()
        except EOFError:
            cmd = "q"
        if cmd == "q":
            show("quit, nothing written")
            return None
        if cmd == "u":
            if marks:
                show(f"removed {marks.pop()}")
            continue
        if cmd == "l":
            for m in marks:
                show(f"  {m.role:8s} {m.point:6s} t={m.t:7.1f}s  ({m.x:.2f}, {m.z:.2f})")
            continue
        if cmd == "w" or (cmd == "" and not todo):
            row, configs, first = live.snapshot()
            try:
                spec, _ = build(base, marks, mode, width, stamp, configs, show, reference)
            except BayError as e:
                show(f"cannot fit: {e}")
                continue
            path = write_spec(spec, out)
            show(f"wrote {path}")
            if live.rows and log_dir is not None:
                from ats_bridge.recorder import attempt_meta, write
                lp = Path(log_dir) / f"bay_{stamp}.parquet"
                write(lp, list(live.rows), live.hello, configs, [],
                      attempt_meta(live.hello, device="bay_capture", scenario=spec["name"],
                                   marks=[{"t": m.t, "role": m.role, "point": m.point} for m in marks]))
                show(f"log (replay with from-log): {lp}")
            return path
        try:
            role, point = parse_cmd(todo[0] if cmd == "" else cmd)
            row, configs, first = live.snapshot()
            m = mark_from_row(row, configs, base, role, point, row_time(row, first))
            if abs(m.speed) > MAX_MARK_SPEED:
                raise BayError(f"moving at {m.speed:+.2f} m/s: stop first")
        except (BayError, KeyError, ValueError) as e:
            show(f"not marked: {e}")
            continue
        marks.append(m)
        show(f"  {role} ({point}) at ({m.x:.2f}, {m.z:.2f})")


def main(argv=None, show=print, ask=input, messages=None):
    ap = argparse.ArgumentParser(prog="python -m deploy.bay", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("capture", "from-log"):
        s = sub.add_parser(name)
        if name == "from-log":
            s.add_argument("log", type=Path)
            s.add_argument("--mark", action="append", help="T:cmd, e.g. 12.5:e 30:br 55:s (default: marks in the log)")
        s.add_argument("--scenario", type=Path, default=BASE, help="base spec (calibrated rig)")
        s.add_argument("--mode", choices=("corners", "centreline"), default="corners")
        s.add_argument("--width", type=float, help="centreline mode: bay width (default: the base box width)")
        s.add_argument("--out", type=Path, default=ROOT / "scenarios")
        s.add_argument("--stamp", default=None, help="name suffix (default: now)")
    c = sub.add_parser("check")
    c.add_argument("spec", type=Path)
    a = ap.parse_args(argv)
    if a.command == "check":
        res = transfer_check(load_scenario(a.spec))
        report(res, show)
        return 0 if res["ok"] else 3
    base = load_scenario(a.scenario)
    stamp = a.stamp or time.strftime("%Y%m%d_%H%M%S")
    try:
        if a.command == "from-log":
            given = None if not a.mark else [parse_mark(s) for s in a.mark]
            marks, configs = marks_from_log(a.log, base, given)
            spec, res = build(base, marks, a.mode, a.width, stamp, configs, show)
            show(f"wrote {write_spec(spec, a.out)}")
            return 0
        path = capture(base, a.mode, a.width, a.out, stamp, Live(messages).start(), ask, show)
        return 0 if path else 1
    except (BayError, FileExistsError) as e:
        show(f"error: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
