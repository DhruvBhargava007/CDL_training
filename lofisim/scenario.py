"""Compile scenarios/*.yaml to tensors, plus batched geometry. Everything is in the scenario frame.

Box frame: u = metres to the right of the into-the-box direction, depth = metres past the opening (inside > 0),
theta = angle of the trailer's *reversing* direction from into_yaw (0 = straight, sign: theta' = -trailer_yaw').

Static obstacles (optional YAML key `obstacles`, scenario frame; ATS telemetry has no sensors, so obstacles are
marked geometry: declared here or captured in the game with deploy.obstacles):
    obstacles:
      - {type: rect, center: [x, z], yaw: rad, half_length: m, half_width: m}   # half_length along fwd(yaw)
      - {type: circle, center: [x, z], radius: m}
A virtual spec (world_origin set) may also carry `obstacles_world` (same schema, ATS world x, z and yaw): real
objects captured in the game (deploy.obstacles capture), converted with world_origin at load time, so they stay
put in the world when the scenario is re-anchored. The obstacles are the union of both lists. Obstacles count in clearance() (so contact = encroachment, and every
collision check, the route planner's included, avoids them). The expert's observation keeps cone_clearance().
"""
import math
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import torch
import yaml

from . import kinematics as K

DEFAULT = Path(__file__).resolve().parents[1] / "scenarios/alley_dock_v1.yaml"


@dataclass
class Scenario:
    spec: dict
    polygon: torch.Tensor    # (N, 2)
    cones: torch.Tensor      # (M, 2)
    cone_radius: float
    box_center: torch.Tensor
    into: torch.Tensor       # unit vector
    right: torch.Tensor
    into_yaw: float
    box_width: float
    box_depth: float
    obstacle_rects: torch.Tensor = field(default=None)    # (R, 5): centre x, z, yaw, half length, half width
    obstacle_circles: torch.Tensor = field(default=None)  # (C, 3): centre x, z, radius

    def __post_init__(self):
        ref = self.polygon
        if self.obstacle_rects is None:
            self.obstacle_rects = ref.new_zeros(0, 5)
        if self.obstacle_circles is None:
            self.obstacle_circles = ref.new_zeros(0, 3)

    @property
    def has_obstacles(self):
        return self.obstacle_rects.shape[-2] + self.obstacle_circles.shape[-2] > 0

    def set_batched_obstacles(self, layouts):
        """Per-env obstacles (evaluation): layouts = B lists of obstacle dicts. Stored padded as (B, R, 5) and
        (B, C, 3); padding rows are zero-size and far away. spec['obstacles'] is left unchanged."""
        dev, dt = self.polygon.device, self.polygon.dtype
        ts = [obstacle_tensors(lay, dev, dt) for lay in layouts]
        R, C = max((r.shape[0] for r, _ in ts), default=0), max((c.shape[0] for _, c in ts), default=0)
        far = 1e6
        rp = torch.tensor([far, far, 0., 0., 0.], device=dev, dtype=dt)
        cp = torch.tensor([far, far, 0.], device=dev, dtype=dt)
        self.obstacle_rects = torch.stack([torch.cat([r, rp.expand(R - r.shape[0], 5)]) for r, _ in ts]) \
            if ts else self.polygon.new_zeros(0, 0, 5)
        self.obstacle_circles = torch.stack([torch.cat([c, cp.expand(C - c.shape[0], 3)]) for _, c in ts]) \
            if ts else self.polygon.new_zeros(0, 0, 3)

    def set_obstacles(self, obstacles):
        """Replace the obstacles (list of schema dicts, scenario frame). Also updates spec['obstacles']."""
        r, c = obstacle_tensors(obstacles, self.polygon.device, self.polygon.dtype)
        self.obstacle_rects, self.obstacle_circles = r, c
        self.spec["obstacles"] = [dict(o) for o in obstacles]
        self.spec.pop("obstacles_world", None)

    @cached_property
    def convex(self):
        return is_convex(self.polygon)

    def box_frame(self, pts):
        """(..., 2) world -> (..., 2) = (u, depth)."""
        d = pts - self.box_center
        return torch.stack((d @ self.right, d @ self.into), -1)

    def rects(self, state, p):
        """(B, 2, 5): centre x, z, yaw, half length, half width for tractor and trailer."""
        t, r = self.spec["rig"]["tractor"], self.spec["rig"]["trailer"]
        B = state.shape[0]
        front, back = p.L1 + t["front_overhang"], torch.full_like(p.L1, t["rear_overhang"])
        c1 = state[:, :2] + ((front - back) / 2)[:, None] * K.fwd(state[:, K.YAW])
        tail, nose = p.L2 + r["rear_overhang"], r["front_overhang"]
        y2 = K.trailer_yaw(state)
        c2 = K.hitch_point(state, p) + ((nose - tail) / 2)[:, None] * K.fwd(y2)
        hw = state.new_tensor([t["width"] / 2, r["width"] / 2]).expand(B, 2)
        hl = torch.stack(((front + back) / 2, (tail + nose) / 2), 1)
        return torch.cat((torch.stack((c1, c2), 1), torch.stack((state[:, K.YAW], y2), 1)[..., None],
                          hl[..., None], hw[..., None]), -1)

    def trailer_rear(self, state, p):
        return K.trailer_point(state, p, p.L2 + self.spec["rig"]["trailer"]["rear_overhang"])

    def trailer_errors(self, state, p):
        """Dict of (B,): rear depth, lateral (worse of rear centre and axle, signed), theta."""
        rear = self.box_frame(self.trailer_rear(state, p))
        axle = self.box_frame(K.trailer_axle(state, p))
        lat = torch.where(rear[:, 0].abs() > axle[:, 0].abs(), rear[:, 0], axle[:, 0])
        theta = K.wrap(self.into_yaw + torch.pi - K.trailer_yaw(state))
        return {"depth": rear[:, 1], "lateral": lat, "theta": theta, "rear_u": rear[:, 0], "axle_u": axle[:, 0],
                    "axle_depth": axle[:, 1]}


def load_scenario(path=DEFAULT, device="cpu", dtype=torch.float32) -> Scenario:
    spec = path if isinstance(path, dict) else yaml.safe_load(Path(path).read_text())
    def t(v): return torch.tensor(v, device=device, dtype=dtype)
    yaw = spec["box"]["into_yaw"]
    into = K.fwd(t(yaw))
    rects, circles = obstacle_tensors(obstacles_of(spec), device, dtype)
    return Scenario(spec, t(spec["yard"]["polygon"]), t(spec["cones"]["positions"]).reshape(-1, 2),
                    spec["cones"]["radius"], t(spec["box"]["opening_center"]), into, -K.left(t(yaw)), yaw,
                    spec["box"]["width"], spec["box"]["depth"], rects, circles)


# ---- obstacles: schema, frames (pure Python, so ats_bridge / deploy can use them without tensors) -----------
OBSTACLE_TYPES = ("rect", "circle")


def check_obstacle(o):
    """Validated copy of one obstacle dict (floats). Raises ValueError."""
    if not isinstance(o, dict) or o.get("type") not in OBSTACLE_TYPES:
        raise ValueError(f"obstacle needs type rect or circle: {o!r}")
    c = [float(v) for v in o["center"]]
    if len(c) != 2:
        raise ValueError(f"obstacle center must be [x, z]: {o!r}")
    out = {k: v for k, v in o.items() if k not in ("center",)}
    out["center"] = c
    if o["type"] == "rect":
        out["yaw"] = float(o.get("yaw", 0.0))
        out["half_length"], out["half_width"] = float(o["half_length"]), float(o["half_width"])
        if out["half_length"] <= 0 or out["half_width"] <= 0:
            raise ValueError(f"rect obstacle needs positive half sizes: {o!r}")
    else:
        out["radius"] = float(o["radius"])
        if out["radius"] <= 0:
            raise ValueError(f"circle obstacle needs a positive radius: {o!r}")
    return out


def _origin(spec):
    o = spec.get("world_origin") or {}
    if any(o.get(k) is None for k in ("x", "z", "yaw")):
        return None
    return float(o["x"]), float(o["z"]), float(o["yaw"])


def obstacle_to_world(o, origin):
    """Scenario-frame obstacle -> ATS world frame, origin = (x, z, yaw) of world_origin (as deploy.virtual)."""
    ox, oz, oyaw = origin
    c, s = math.cos(oyaw), math.sin(oyaw)
    px, pz = o["center"]
    out = dict(o, center=[ox + c * px + s * pz, oz - s * px + c * pz])
    if o["type"] == "rect":
        out["yaw"] = _wrap(o["yaw"] + oyaw)
    return out


def obstacle_from_world(o, origin):
    ox, oz, oyaw = origin
    c, s = math.cos(oyaw), math.sin(oyaw)
    dx, dz = o["center"][0] - ox, o["center"][1] - oz
    out = dict(o, center=[c * dx - s * dz, s * dx + c * dz])
    if o["type"] == "rect":
        out["yaw"] = _wrap(o["yaw"] - oyaw)
    return out


def _wrap(a):
    return math.pi - (math.pi - a) % (2 * math.pi)


def obstacles_of(spec):
    """All obstacles as validated dicts in the scenario frame: spec['obstacles'] plus spec['obstacles_world']
    converted with world_origin (ValueError if obstacles_world is given without a world_origin)."""
    out = [check_obstacle(o) for o in spec.get("obstacles") or []]
    if spec.get("obstacles_world"):
        origin = _origin(spec)
        if origin is None:
            raise ValueError("obstacles_world needs a world_origin")
        out += [obstacle_from_world(check_obstacle(o), origin) for o in spec["obstacles_world"]]
    return out


def obstacle_tensors(obstacles, device="cpu", dtype=torch.float32):
    """(rects (R, 5), circles (C, 3)) from a list of scenario-frame obstacle dicts."""
    obstacles = [check_obstacle(o) for o in obstacles]
    r = [[*o["center"], o["yaw"], o["half_length"], o["half_width"]] for o in obstacles if o["type"] == "rect"]
    c = [[*o["center"], o["radius"]] for o in obstacles if o["type"] == "circle"]
    return (torch.tensor(r, device=device, dtype=dtype).reshape(-1, 5),
            torch.tensor(c, device=device, dtype=dtype).reshape(-1, 3))


def corners(rect):
    """(..., 5) -> (..., 4, 2)."""
    f, lf = K.fwd(rect[..., 2]), K.left(rect[..., 2])
    c, hl, hw = rect[..., :2], rect[..., 3:4], rect[..., 4:5]
    return torch.stack((c + hl * f + hw * lf, c + hl * f - hw * lf, c - hl * f - hw * lf, c - hl * f + hw * lf), -2)


def in_polygon(pts, poly):
    """Even-odd test, (..., 2) vs (N, 2) -> (...)."""
    a, b = poly, poly.roll(-1, 0)
    x, z = pts[..., 0:1], pts[..., 1:2]
    crosses = (a[:, 1] > z) != (b[:, 1] > z)
    dz = b[:, 1] - a[:, 1]
    xi = a[:, 0] + (z - a[:, 1]) * (b[:, 0] - a[:, 0]) / torch.where(dz == 0, torch.ones_like(dz), dz)
    return ((crosses & (x < xi)).sum(-1) % 2) == 1


def point_rect_distance(pts, rect):
    """Distance from points (M, 2) to filled rects (..., 5) -> (..., M); 0 inside."""
    d = pts - rect[..., None, :2]
    f, lf = K.fwd(rect[..., 2])[..., None, :], K.left(rect[..., 2])[..., None, :]
    a = ((d * f).sum(-1).abs() - rect[..., 3:4]).clamp(min=0)
    b = ((d * lf).sum(-1).abs() - rect[..., 4:5]).clamp(min=0)
    return torch.sqrt(a * a + b * b)


def cone_clearance(sc: Scenario, rects):
    """Smallest body-surface to cone-surface distance (B,); negative means contact."""
    if sc.cones.shape[0] == 0:
        return rects.new_full(rects.shape[:1], torch.inf)
    return point_rect_distance(sc.cones, rects).amin((-1, -2)) - sc.cone_radius


def rect_rect_clearance(a, b):
    """Filled rects a (..., 5) vs b (R, 5) -> (..., R): surface distance if apart, minus the penetration depth
    (smallest separating-axis overlap) if they overlap; touching = 0. Per-env b (B, R, 5) needs a (B, N, 5)."""
    shape = (*a.shape[:-1], b.shape[-2], 5)
    A = a[..., None, :].expand(shape)
    Bb = b.expand(shape) if b.dim() == 2 else b[:, None].expand(shape)
    ca, cb = A[..., :2], Bb[..., :2]
    fa, la, fb, lb = K.fwd(A[..., 2]), K.left(A[..., 2]), K.fwd(Bb[..., 2]), K.left(Bb[..., 2])
    pen = None
    for ax in (fa, la, fb, lb):
        ra = A[..., 3] * (fa * ax).sum(-1).abs() + A[..., 4] * (la * ax).sum(-1).abs()
        rb = Bb[..., 3] * (fb * ax).sum(-1).abs() + Bb[..., 4] * (lb * ax).sum(-1).abs()
        o = ra + rb - ((ca - cb) * ax).sum(-1).abs()
        pen = o if pen is None else torch.minimum(pen, o)

    def d(pts, r):  # pts (..., R, 4, 2) vs rect (..., R, 5) -> (..., R)
        q = pts - r[..., None, :2]
        f, lf = K.fwd(r[..., 2])[..., None, :], K.left(r[..., 2])[..., None, :]
        u = ((q * f).sum(-1).abs() - r[..., None, 3]).clamp(min=0)
        v = ((q * lf).sum(-1).abs() - r[..., None, 4]).clamp(min=0)
        return torch.sqrt(u * u + v * v).amin(-1)
    # apart: the closest pair includes a vertex of one rect (convex polygons)
    apart = torch.minimum(d(corners(A), Bb), d(corners(Bb), A))
    return torch.where(pen > 0, -pen, apart)


def _cull(rects, obs, rad, far):
    """Shared (R, k) obstacles whose bounding circle (radius rad) comes within `far` of the batch's bounding box."""
    lo = rects[..., :2].reshape(-1, 2).min(0).values
    hi = rects[..., :2].reshape(-1, 2).max(0).values
    reach = float((rects[..., 3] + rects[..., 4]).max()) + far
    c = obs[:, :2]
    d = torch.maximum(torch.maximum(lo - c, c - hi), torch.zeros_like(c)).norm(dim=-1)
    return obs[d - rad <= reach]


def obstacle_clearance(sc: Scenario, rects, far=5.0):
    """Smallest body-surface to obstacle-surface distance (B,) over both bodies; negative means contact. Shared
    obstacles farther than `far` m from every footprint are skipped (the result is then capped near `far`)."""
    out = rects.new_full(rects.shape[:1], torch.inf)
    c = sc.obstacle_circles.to(rects)
    if c.dim() == 2 and c.shape[0] > 8:
        c = _cull(rects, c, c[:, 2], far)
    if c.shape[-2]:
        if c.dim() == 2:
            d = point_rect_distance(c[:, :2], rects) - c[:, 2]
        else:  # per env: rects (B, N, 5), circles (B, C, 3)
            q = c[:, None, :, :2] - rects[..., None, :2]
            f, lf = K.fwd(rects[..., 2])[..., None, :], K.left(rects[..., 2])[..., None, :]
            u = ((q * f).sum(-1).abs() - rects[..., 3:4]).clamp(min=0)
            v = ((q * lf).sum(-1).abs() - rects[..., 4:5]).clamp(min=0)
            d = torch.sqrt(u * u + v * v) - c[:, None, :, 2]
        out = torch.minimum(out, d.amin((-1, -2)))
    r = sc.obstacle_rects.to(rects)
    if r.dim() == 2 and r.shape[0] > 8:
        r = _cull(rects, r, torch.hypot(r[:, 3], r[:, 4]), far)
    if r.shape[-2]:
        out = torch.minimum(out, rect_rect_clearance(rects, r).amin((-1, -2)))
    return out


def clearance(sc: Scenario, rects):
    """Smallest body-surface to cone- or obstacle-surface distance (B,); negative means contact. Without
    obstacles this is cone_clearance()."""
    c = cone_clearance(sc, rects)
    if not sc.has_obstacles:
        return c
    return torch.minimum(c, obstacle_clearance(sc, rects))


def is_convex(poly):
    a, b = poly.roll(-1, 0) - poly, poly.roll(-2, 0) - poly.roll(-1, 0)
    c = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    return bool((c >= 0).all() or (c <= 0).all())


def outside_yard(sc: Scenario, rects):
    """Any corner outside, or (concave yards) a body edge crossing a yard edge."""
    cs = corners(rects)
    out = ~in_polygon(cs, sc.polygon).all(-1).all(-1)
    if sc.convex:
        return out
    a, b = cs[..., None, :], cs.roll(-1, -2)[..., None, :]
    c, d = sc.polygon, sc.polygon.roll(-1, 0)
    def cross(o, p, q): return (p[..., 0] - o[..., 0]) * (q[..., 1] - o[..., 1]) - \
        (p[..., 1] - o[..., 1]) * (q[..., 0] - o[..., 0])
    hit = (cross(a, b, c) * cross(a, b, d) < 0) & (cross(c, d, a) * cross(c, d, b) < 0)
    return out | hit.any(-1).any(-1).any(-1)


# ---- recover-first rules (CLAUDE.md "The scenario", 2026-11-25) -------------------------------------------
RULE_DEFAULTS = {  # used when an older spec lacks a section; same values as scenarios/alley_dock_v1.yaml v2
    "penalties": {"pullup": 1, "encroachment": 1, "jackknife": 1, "final_lateral_per_m": 2.0,
                  "final_heading_per_rad": 5.0},
    "rescue": {"max_pullups_per_segment": 4, "max_segment_s": 120.0, "hard_hitch": 1.5707963267948966},
    "hard_stop": {"yard_margin": 5.0},
}


def rules(spec):
    """Flat dict of the recover-first thresholds and penalty points, with defaults for older specs.
    The jackknife warning is failure.jackknife_warn if present, else failure.max_hitch."""
    f = spec["failure"]
    out = {"jackknife_warn": f.get("jackknife_warn", f["max_hitch"]), "time_limit_s": f["time_limit_s"]}
    for sec, d in RULE_DEFAULTS.items():
        out.update({**d, **(spec.get(sec) or {})})
    return out


def box_lines(sc: Scenario):
    """(3, 2, 2) segments of the painted box: left side, right side, back line (the opening is open)."""
    w, D = sc.box_width / 2, sc.box_depth
    def p(u, d): return sc.box_center + u * sc.right + d * sc.into
    return torch.stack([torch.stack(s) for s in ((p(-w, 0), p(-w, D)), (p(w, 0), p(w, D)), (p(-w, D), p(w, D)))])


def rect_segment_overlap(rects, segs):
    """Filled rects (..., 5) vs segments (S, 2, 2) -> (..., S) bool, separating-axis test (touching counts)."""
    c, yaw, hl, hw = rects[..., None, :2], rects[..., None, 2], rects[..., None, 3], rects[..., None, 4]
    a, b = segs[:, 0], segs[:, 1]
    f, lf = K.fwd(yaw), K.left(yaw)
    d = b - a
    n = torch.stack((-d[:, 1], d[:, 0]), -1) / d.norm(dim=-1, keepdim=True).clamp(min=1e-9)
    sep = False
    for ax, r in ((f, hl), (lf, hw), (n, None)):
        pc = (c * ax).sum(-1)
        rad = r if r is not None else hl * (f * ax).sum(-1).abs() + hw * (lf * ax).sum(-1).abs()
        pa, pb = (a * ax).sum(-1), (b * ax).sum(-1)
        sep = sep | (torch.maximum(pa, pb) < pc - rad) | (torch.minimum(pa, pb) > pc + rad)
    return ~sep


def encroachment(sc: Scenario, rects):
    """(B,) bool: any footprint over the yard line or a box line, or touching a cone or an obstacle."""
    return outside_yard(sc, rects) | (clearance(sc, rects) < 0) | \
        rect_segment_overlap(rects, box_lines(sc).to(rects)).any(-1).any(-1)


def outside_distance(pts, poly):
    """(..., 2) -> (...) distance outside the polygon (0 inside)."""
    a, b = poly, poly.roll(-1, 0)
    ab = b - a
    t = (((pts[..., None, :] - a) * ab).sum(-1) / (ab * ab).sum(-1).clamp(min=1e-12)).clamp(0, 1)
    d = (pts[..., None, :] - (a + t[..., None] * ab)).norm(dim=-1).amin(-1)
    return torch.where(in_polygon(pts, poly), torch.zeros_like(d), d)


def hard_stop(sc: Scenario, rects, margin):
    """(B,) bool: some footprint corner more than `margin` m outside the yard polygon."""
    return (outside_distance(corners(rects), sc.polygon) > margin).any(-1).any(-1)
