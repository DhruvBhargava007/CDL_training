"""Static obstacles: capture them in the game from telemetry (read-only), or add them by hand, into a new spec.

    uv run python -m deploy.obstacles capture --scenario scenarios/<virtual>.yaml [--point front]
    uv run python -m deploy.obstacles add --scenario scenarios/<any>.yaml --rect x,z,yaw_deg,L,W [--circle x,z,r]
                                          [--world]       (negative first value: --rect=-5,3,0,16.2,2.6)
    uv run python -m deploy.obstacles list --scenario scenarios/<any>.yaml

ATS telemetry has no sensors (no camera, lidar or object list), so the coach cannot see parked trailers, containers
or poles. Obstacles are MARKED GEOMETRY: declared in the scenario YAML (`obstacles`, scenario frame) or captured
here by driving up to them (`obstacles_world`, ATS world frame, so they stay put if the yard is re-anchored). Schema
in lofisim.scenario: {type: rect, center: [x, z], yaw: rad, half_length, half_width} or
{type: circle, center: [x, z], radius}. lofisim, the route planner and the scorer all treat contact with an
obstacle like touching a cone (encroachment).

capture: nothing is ever sent to the game (telemetry only, through ats_bridge.client.stream, i.e. the hub on 45892
when it runs). Stop with the chosen REFERENCE POINT touching an obstacle corner (or a point on a pole/round
object) and press Enter; after the corners of one obstacle, type `r` (fit a rectangle, 3 or 4 corners) or `c`
(fit a circle: 3+ points on its edge, or 1 point = the centre of a thin pole with --pole-radius). Reference
points (footprints use the spec rig's overhangs and widths, which are NOT measured: see the YAML rig):
  f / fl / fr = tractor front bumper centre / front-left / front-right corner
  rl / rr / rc = trailer rear-left / rear-right corner / rear centre
Commands: Enter = mark; p <point> = switch reference point; r = finish as rectangle; c = finish as circle;
u = undo the last mark (or the last obstacle if no marks are pending); l = list; w = write; q = quit.
The new spec is written next to the input as <name>_obst_<stamp>.yaml (the input is never edited).
"""
import argparse
import copy
import math
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import yaml

from ats_bridge.geometry import wrap
from ats_bridge.scorer import Body, Rig, load_scenario

ROOT = Path(__file__).resolve().parents[1]
MAX_MARK_SPEED = 0.15  # m/s
POINTS = {"f": "front", "fl": "front-left", "fr": "front-right", "rl": "rear-left", "rr": "rear-right",
          "rc": "rear-centre"}


class ObstacleError(ValueError):
    pass


@dataclass
class Mark:
    point: str      # reference point name (POINTS values)
    x: float        # world position of the reference point
    z: float
    truck: tuple    # tractor pose x, z, yaw, hitch (world, rear-axle centre)
    speed: float


# ---- reference points from telemetry ----------------------------------------------------------------
def reference_point(row, configs, spec, point):
    """World (x, z) of the reference point for one telemetry row. Raises ObstacleError."""
    from .ats_driver import truck_state
    st = truck_state(row, configs or {})
    if st is None:
        raise ObstacleError("no truck pose in telemetry")
    rig = Rig.build(spec, configs or None)
    if point.startswith("front"):
        q = [row.get(f"truck.world.placement.{k}") for k in ("x", "z", "yaw")]
        body = Body(*q, rig.tractor_front, rig.tractor_rear, rig.tractor_half)
        lz = rig.tractor_front
        half = rig.tractor_half
    else:
        if st.hitch is None or row.get("trailer.connected") is False:
            raise ObstacleError("no trailer attached (use a front point)")
        q = [row.get(f"trailer.world.placement.{k}") for k in ("x", "z", "yaw")]
        if None in q:
            raise ObstacleError("no trailer pose in telemetry")
        body = Body(*q, rig.trailer_front, rig.trailer_rear, rig.trailer_half)
        lz = rig.trailer_rear
        half = rig.trailer_half
    lx = {"left": -half, "right": half}.get(point.split("-")[-1], 0.0)  # SCS local +x is the driver's right
    x, z = body.point(lx, lz)
    return Mark(point, float(x), float(z), (st.x, st.z, st.yaw, st.hitch), float(st.v))


# ---- fits --------------------------------------------------------------------------------------------
def _box_in_frame(pts, psi):
    """Bounding box of pts in the frame with forward fwd(psi): (centre (2,), half_length, half_width, corners)."""
    f = np.array([-math.sin(psi), -math.cos(psi)])
    lf = np.array([-math.cos(psi), math.sin(psi)])
    a, b = pts @ f, pts @ lf
    ca, cb = (a.max() + a.min()) / 2, (b.max() + b.min()) / 2
    hl, hw = (a.max() - a.min()) / 2, (b.max() - b.min()) / 2
    c = ca * f + cb * lf
    corners = np.array([c + sa * hl * f + sb * hw * lf for sa in (1, -1) for sb in (1, -1)])
    return c, hl, hw, corners


def fit_rect(points, pad=0.0):
    """Rectangle through 3 or 4 marked corners (any order). Searches the axis yaw; the cost is the squared distance
    of each mark to its nearest corner of the bounding box in that frame (exact corners give 0, so 3 corners of
    a rectangle are enough). Returns (obstacle dict, residual max m). yaw is reported in [0, pi) with
    half_length >= half_width."""
    pts = np.asarray(points, float)
    if len(pts) < 3:
        raise ObstacleError(f"a rectangle needs 3 or 4 corners (have {len(pts)})")

    def cost(psi):
        _, _, _, cs = _box_in_frame(pts, psi)
        return float((np.min(((pts[:, None] - cs[None]) ** 2).sum(-1), 1)).sum())

    grid = np.radians(np.arange(0.0, 90.0, 0.25))
    best = min(grid, key=cost)
    lo, hi = best - np.radians(0.25), best + np.radians(0.25)
    g = (math.sqrt(5) - 1) / 2
    for _ in range(60):
        a, b = hi - g * (hi - lo), lo + g * (hi - lo)
        if cost(a) < cost(b):
            hi = b
        else:
            lo = a
    psi = (lo + hi) / 2
    c, hl, hw, cs = _box_in_frame(pts, psi)
    if hw > hl:
        psi, hl, hw = psi + math.pi / 2, hw, hl
    psi = psi % math.pi
    res = float(np.sqrt(np.min(((pts[:, None] - cs[None]) ** 2).sum(-1), 1)).max())
    if hl < 0.05 or hw < 0.05:
        raise ObstacleError("degenerate rectangle (marks on a line?)")
    return {"type": "rect", "center": [float(c[0]), float(c[1])], "yaw": float(wrap(psi)),
            "half_length": float(hl + pad), "half_width": float(hw + pad)}, res


def fit_circle(points, pad=0.0, pole_radius=None):
    """Least-squares (Kasa) circle through 3+ edge points, or 1 point = centre with radius pole_radius.
    Returns (obstacle dict, residual max m)."""
    pts = np.asarray(points, float)
    if len(pts) == 1 and pole_radius:
        return {"type": "circle", "center": [float(pts[0, 0]), float(pts[0, 1])], "radius": float(pole_radius + pad)}, 0.0
    if len(pts) < 3:
        raise ObstacleError("a circle needs 3+ points on its edge (or 1 point with --pole-radius)")
    A = np.c_[2 * pts, np.ones(len(pts))]
    y = (pts ** 2).sum(1)
    (cx, cz, k), *_ = np.linalg.lstsq(A, y, rcond=None)
    r2 = k + cx * cx + cz * cz
    if r2 <= 0 or not np.isfinite(r2):
        raise ObstacleError("circle fit failed (points collinear?)")
    r = math.sqrt(r2)
    res = float(np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cz) - r).max())
    return {"type": "circle", "center": [float(cx), float(cz)], "radius": float(r + pad)}, res


def parse_rect(s):
    """'x,z,yaw_deg,L,W' (full length and width, metres) -> obstacle dict."""
    v = [float(t) for t in s.split(",")]
    if len(v) != 5 or v[3] <= 0 or v[4] <= 0:
        raise ObstacleError(f"--rect wants x,z,yaw_deg,L,W with positive L and W: {s!r}")
    return {"type": "rect", "center": v[:2], "yaw": math.radians(v[2]), "half_length": v[3] / 2,
            "half_width": v[4] / 2}


def parse_circle(s):
    v = [float(t) for t in s.split(",")]
    if len(v) != 3 or v[2] <= 0:
        raise ObstacleError(f"--circle wants x,z,r with positive r: {s!r}")
    return {"type": "circle", "center": v[:2], "radius": v[2]}


# ---- spec ---------------------------------------------------------------------------------------------
def with_obstacles(spec, obstacles, stamp, world=True, capture=None):
    """New spec (renamed <name>_obst_<stamp>) with obstacles appended (world frame -> obstacles_world, else
    obstacles), checked against the box and the start pose."""
    from deploy.virtual import add_obstacles
    out = add_obstacles(spec, obstacles, world=world)
    out["name"] = f"{spec['name']}_obst_{stamp}"
    if capture is not None:
        out["obstacles_capture"] = capture
    return out


def check_spec(spec):
    """Warnings (list of str): obstacles over the box, touching the rig at the start pose, or outside the yard."""
    import torch

    from lofisim import kinematics as K
    from lofisim import scenario as S
    sc = S.load_scenario(copy.deepcopy(spec))
    out = []
    p = K.ParamRanges.nominal(sc.spec["rig"]).sample(1, "cpu")
    st = sc.spec["start"]
    s = torch.tensor([[*st["tractor_rear_axle"], st["tractor_yaw"], st["hitch"], 0.0, 0.0]])
    clr = float(S.obstacle_clearance(sc, sc.rects(s, p))[0])
    if clr < 0:
        out.append(f"an obstacle overlaps the rig at the start pose (C0) by {-clr:.2f} m")
    elif clr < 0.5:
        out.append(f"an obstacle is only {clr:.2f} m from the rig at the start pose (C0)")
    w, D = sc.box_width / 2, sc.box_depth
    box = torch.tensor([[*(sc.box_center + D / 2 * sc.into).tolist(), sc.into_yaw, D / 2, w]])
    b = float(S.obstacle_clearance(sc, box[None])[0])
    if b < 0:
        out.append("an obstacle overlaps the dock box: the slot cannot be used")
    for i, o in enumerate(S.obstacles_of(sc.spec)):
        if not bool(S.in_polygon(torch.tensor(o["center"]), sc.polygon)):
            out.append(f"obstacle {i} is centred outside the yard polygon")
    return out


def write_spec(spec, out_dir, source):
    path = Path(out_dir) / f"{spec['name']}.yaml"
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    head = (f"# {source} + static obstacles by deploy.obstacles. obstacles_world = captured in the game (ATS world "
            "frame), obstacles = scenario frame.\n")
    path.write_text(head + yaml.safe_dump(_plain(spec), sort_keys=False))
    return path


def _plain(x):
    if isinstance(x, dict):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_plain(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    return x


def describe(o):
    c = o["center"]
    if o["type"] == "rect":
        return (f"rect centre ({c[0]:.2f}, {c[1]:.2f}) yaw {math.degrees(o['yaw']):.1f} deg "
                f"{2 * o['half_length']:.2f} x {2 * o['half_width']:.2f} m")
    return f"circle centre ({c[0]:.2f}, {c[1]:.2f}) r {o['radius']:.2f} m"


# ---- interactive capture ---------------------------------------------------------------------------------
def capture(spec, src, out, stamp, live, point="front", pad=0.1, pole_radius=0.3, ask=input, show=print):
    """Interactive marking. Returns the written path or None. live: deploy.bay.Live-like (snapshot())."""
    from deploy.virtual import origin_of
    try:
        origin_of(spec)
    except ValueError as e:
        raise ObstacleError(f"{e}: anchor it first (deploy.virtual / deploy.bay)") from e
    show(__doc__.split("capture: ")[1].split("The new spec")[0].strip())
    end = time.monotonic() + 10
    while live.snapshot()[0] is None and time.monotonic() < end:
        time.sleep(0.05)
    if live.snapshot()[0] is None:
        raise ObstacleError("no telemetry (ATS running with the plugin? hub or plugin free?)")
    pending, done, log = [], [], []
    while True:
        try:
            cmd = ask(f"[{len(done)} obstacles, {len(pending)} marks, point {point}] > ").strip().lower()
        except EOFError:
            cmd = "q"
        if cmd == "q":
            show("quit, nothing written")
            return None
        if cmd.startswith("p"):
            name = cmd[1:].strip()
            if name not in POINTS:
                show(f"unknown point {name!r}: one of {', '.join(POINTS)}")
            else:
                point = POINTS[name]
            continue
        if cmd == "u":
            if pending:
                show(f"removed mark {pending.pop()}")
            elif done:
                show(f"removed obstacle {describe(done.pop())}")
                log.pop()
            continue
        if cmd == "l":
            for o in done:
                show("  " + describe(o))
            for m in pending:
                show(f"  pending {m.point} ({m.x:.2f}, {m.z:.2f})")
            continue
        if cmd in ("r", "c"):
            pts = [(m.x, m.z) for m in pending]
            try:
                o, res = fit_rect(pts, pad) if cmd == "r" else fit_circle(pts, pad, pole_radius)
            except ObstacleError as e:
                show(f"cannot fit: {e}")
                continue
            if res > 0.3:
                show(f"  WARNING: a mark is {res:.2f} m off the fitted shape; `u` and re-mark if wrong")
            done.append(o)
            log.append({"type": o["type"], "residual_max_m": round(res, 3), "marks": [
                {**asdict(m), "truck": [None if v is None else round(v, 4) for v in m.truck]} for m in pending]})
            pending = []
            show(f"  obstacle {len(done)}: {describe(o)} (residual {res:.2f} m)")
            continue
        if cmd == "w":
            if pending:
                show("finish the pending marks with r or c (or u) first")
                continue
            if not done:
                show("no obstacles yet")
                continue
            new = with_obstacles(spec, done, stamp, world=True, capture={
                "captured_at": stamp, "pad_m": pad, "source": src, "obstacles": log,
                "note": "reference points use the spec rig's overhangs/widths (not measured)"})
            for w in check_spec(new):
                show(f"  WARNING: {w}")
            path = write_spec(new, out, src)
            show(f"wrote {path}")
            return path
        if cmd != "":
            show("commands: Enter, p <point>, r, c, u, l, w, q")
            continue
        row, configs, _ = live.snapshot()
        try:
            m = reference_point(row, configs, spec, point)
            if abs(m.speed) > MAX_MARK_SPEED:
                raise ObstacleError(f"moving at {m.speed:+.2f} m/s: stop first")
        except (ObstacleError, KeyError, ValueError) as e:
            show(f"not marked: {e}")
            continue
        pending.append(m)
        show(f"  {point} at ({m.x:.2f}, {m.z:.2f})")


def main(argv=None, show=print, ask=input, messages=None):
    ap = argparse.ArgumentParser(prog="python -m deploy.obstacles", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    c = sub.add_parser("capture", help="mark obstacle corners with the truck (telemetry only)")
    c.add_argument("--scenario", type=Path, required=True, help="an anchored spec (deploy.virtual / deploy.bay)")
    c.add_argument("--point", choices=sorted(POINTS.values()), default="front")
    c.add_argument("--pad", type=float, default=0.1, help="m added on every side of a fitted obstacle")
    c.add_argument("--pole-radius", type=float, default=0.3, help="m, circle from a single mark")
    a_ = sub.add_parser("add", help="add obstacles by hand")
    a_.add_argument("--scenario", type=Path, required=True)
    a_.add_argument("--rect", action="append", default=[], help="x,z,yaw_deg,L,W (full length/width, m)")
    a_.add_argument("--circle", action="append", default=[], help="x,z,r")
    a_.add_argument("--world", action="store_true", help="coordinates are ATS world (needs world_origin)")
    ls = sub.add_parser("list")
    ls.add_argument("--scenario", type=Path, required=True)
    for s in (c, a_):
        s.add_argument("--out", type=Path, default=None, help="directory (default: next to the input)")
        s.add_argument("--stamp", default=None)
    a = ap.parse_args(argv)
    spec = load_scenario(a.scenario)
    if a.command == "list":
        from lofisim.scenario import obstacles_of
        obs = obstacles_of(spec)
        show(f"{len(obs)} obstacles (scenario frame):")
        for o in obs:
            show("  " + describe(o))
        return 0
    stamp = a.stamp or time.strftime("%Y%m%d_%H%M%S")
    out = a.out or a.scenario.parent
    try:
        if a.command == "add":
            obs = [parse_rect(s) for s in a.rect] + [parse_circle(s) for s in a.circle]
            if not obs:
                show("nothing to add (--rect / --circle)")
                return 1
            new = with_obstacles(spec, obs, stamp, world=a.world)
            for w in check_spec(new):
                show(f"WARNING: {w}")
            show(f"wrote {write_spec(new, out, a.scenario.name)}")
            return 0
        from .bay import Live
        path = capture(spec, a.scenario.name, out, stamp, Live(messages).start(), a.point, a.pad,
                       a.pole_radius, ask, show)
        return 0 if path else 1
    except (ObstacleError, FileExistsError, ValueError) as e:
        show(f"error: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
