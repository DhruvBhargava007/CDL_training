"""Compile scenarios/*.yaml to tensors, plus batched geometry. Everything is in the scenario frame.

Box frame: u = metres to the right of the into-the-box direction, depth = metres past the opening (inside > 0),
theta = angle of the trailer's *reversing* direction from into_yaw (0 = straight, sign: theta' = -trailer_yaw').
"""
from dataclasses import dataclass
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
    return Scenario(spec, t(spec["yard"]["polygon"]), t(spec["cones"]["positions"]).reshape(-1, 2),
                    spec["cones"]["radius"], t(spec["box"]["opening_center"]), into, -K.left(t(yaw)), yaw,
                    spec["box"]["width"], spec["box"]["depth"])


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


def clearance(sc: Scenario, rects):
    """Smallest body-surface to cone-surface distance (B,); negative means contact."""
    if sc.cones.shape[0] == 0:
        return rects.new_full(rects.shape[:1], torch.inf)
    return point_rect_distance(sc.cones, rects).amin((-1, -2)) - sc.cone_radius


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
    """(B,) bool: any footprint over the yard line or a box line, or touching a cone."""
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
