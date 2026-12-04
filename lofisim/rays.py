"""Directional, body-relative obstacle clearance features (batched): what an obstacle-aware expert observes.

    feats = ray_features(rects, obs_rects, obs_circles, poly, box_frame)   # (B, len(RAY_KEYS)), scaled ~[0, 1]

rects: (B, 2, 5) rig footprints (lofisim.scenario.Scenario.rects: tractor, trailer; centre x, z, yaw, half length,
half width). Obstacles as in lofisim.scenario: rects (R, 5) or per env (B, R, 5), circles (C, 3) or (B, C, 3)
(padding rows of zero size far away are harmless). poly: the yard polygon (N, 2) or per env (B, N, 2) (padding by a
repeated vertex is harmless). box_frame: points (..., 2) -> (..., 2) = (u right of the into direction, depth past
the opening), e.g. Scenario.box_frame or the canonical frame (u = x, depth = -z).

Rays (12) start on the footprint and measure the free distance to the nearest obstacle edge / circle or the yard
line, clamped at RAY_MAX m and divided by it (1 = free, 0 = touching / the origin is inside an obstacle or outside
the yard). Directions are body relative (f = the body's forward, l = its left):
  trailer rear-left corner: -f, (-f + l)/sqrt2, +l      trailer rear-right corner: -f, (-f - l)/sqrt2, -l
  trailer side middles: +l (left middle), -l (right middle)
  tractor front-left corner: +f, +l                      tractor front-right corner: +f, -l
Nearest obstacle (4): the obstacle point closest to the rig's spine (trailer rear centre -> kingpin -> tractor
front centre, 9 samples) within NEAR_MAX m: its box-frame u / 20 and depth / 20, the side it is on relative to the
trailer (+1 left, -1 right; 0 = none within range) and the distance / NEAR_MAX (1 = none). Cones and painted box
lines are not obstacles here (the expert's cone clearance covers them).
"""
import math

import torch

from . import kinematics as K

RAY_MAX = 8.0
NEAR_MAX = 15.0
RAY_KEYS = ("ray_trl_back", "ray_trl_backleft", "ray_trl_left", "ray_trr_back", "ray_trr_backright", "ray_trr_right",
            "ray_trm_left", "ray_trm_right", "ray_tfl_fwd", "ray_tfl_left", "ray_tfr_fwd", "ray_tfr_right",
            "near_u", "near_depth", "near_side", "near_dist")
FAR = 1e5


def ray_origins(rects):
    """(B, 12, 2) origins and (B, 12, 2) unit directions, in RAY_KEYS order."""
    c, yaw, hl, hw = rects[..., :2], rects[..., 2], rects[..., 3:4], rects[..., 4:5]
    f, lf = K.fwd(yaw), K.left(yaw)  # (B, 2, 2)
    tc, tf, tl, thl, thw = c[:, 1], f[:, 1], lf[:, 1], hl[:, 1], hw[:, 1]  # trailer
    kc, kf, kl, khl, khw = c[:, 0], f[:, 0], lf[:, 0], hl[:, 0], hw[:, 0]  # tractor
    rl, rr = tc - thl * tf + thw * tl, tc - thl * tf - thw * tl
    ml, mr = tc + thw * tl, tc - thw * tl
    fl, fr = kc + khl * kf + khw * kl, kc + khl * kf - khw * kl
    s = 1 / math.sqrt(2)
    o = torch.stack([rl, rl, rl, rr, rr, rr, ml, mr, fl, fl, fr, fr], 1)
    d = torch.stack([-tf, (-tf + tl) * s, tl, -tf, (-tf - tl) * s, -tl, tl, -tl, kf, kl, kf, -kl], 1)
    return o, d


def _batched(t, B):
    return t[None].expand(B, *t.shape) if t.dim() == 2 else t


def _rect_segments(r):
    """(B, R, 5) -> (B, 4R, 2, 2) edges."""
    f, lf = K.fwd(r[..., 2]), K.left(r[..., 2])
    c, hl, hw = r[..., :2], r[..., 3:4], r[..., 4:5]
    cs = torch.stack((c + hl * f + hw * lf, c + hl * f - hw * lf, c - hl * f - hw * lf, c - hl * f + hw * lf), -2)
    segs = torch.stack((cs, cs.roll(-1, -2)), -2)  # (B, R, 4, 2, 2)
    return segs.reshape(r.shape[0], -1, 2, 2)


def _cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def ray_segments(o, d, segs):
    """Ray (B, N, 2) origin / unit direction vs segments (B, S, 2, 2) -> (B, N) nearest hit distance (inf)."""
    if segs.shape[1] == 0:
        return o.new_full(o.shape[:2], float("inf"))
    a, e = segs[:, None, :, 0], segs[:, None, :, 1] - segs[:, None, :, 0]  # (B, 1, S, 2)
    oo, dd = o[:, :, None], d[:, :, None]
    den = _cross(dd, e)
    ok = den.abs() > 1e-9
    den = torch.where(ok, den, torch.ones_like(den))
    t = _cross(a - oo, e) / den
    s = _cross(a - oo, dd) / den
    hit = ok & (t >= 0) & (s >= 0) & (s <= 1)
    return torch.where(hit, t, torch.full_like(t, float("inf"))).amin(-1)


def ray_circles(o, d, circ):
    """(B, N) distance to the nearest circle along each ray (0 if the origin is inside one, inf if none)."""
    if circ.shape[1] == 0:
        return o.new_full(o.shape[:2], float("inf"))
    q = o[:, :, None] - circ[:, None, :, :2]
    b = (q * d[:, :, None]).sum(-1)
    cc = (q * q).sum(-1) - circ[:, None, :, 2] ** 2
    disc = b * b - cc
    t = -b - disc.clamp(min=0).sqrt()
    inside = cc <= 0
    hit = (disc >= 0) & (t >= 0)
    t = torch.where(inside, torch.zeros_like(t), torch.where(hit, t, torch.full_like(t, float("inf"))))
    return t.amin(-1)


def _in_rects(p, r):
    """(B, N, 2) points in any rect (B, R, 5) -> (B, N) bool."""
    if r.shape[1] == 0:
        return torch.zeros(p.shape[:2], dtype=torch.bool, device=p.device)
    q = p[:, :, None] - r[:, None, :, :2]
    f, lf = K.fwd(r[..., 2])[:, None], K.left(r[..., 2])[:, None]
    return (((q * f).sum(-1).abs() <= r[:, None, :, 3]) & ((q * lf).sum(-1).abs() <= r[:, None, :, 4])).any(-1)


def _in_poly(p, poly):
    """(B, N, 2) points vs (B, M, 2) polygons -> (B, N) bool (even-odd)."""
    a, b = poly[:, None], poly.roll(-1, 1)[:, None]
    x, z = p[..., 0:1], p[..., 1:2]
    crosses = (a[..., 1] > z) != (b[..., 1] > z)
    dz = b[..., 1] - a[..., 1]
    xi = a[..., 0] + (z - a[..., 1]) * (b[..., 0] - a[..., 0]) / torch.where(dz == 0, torch.ones_like(dz), dz)
    return ((crosses & (x < xi)).sum(-1) % 2) == 1


def ray_distances(rects, obs_rects, obs_circles, poly):
    """(B, 12) metres of free space along each ray (not clamped; 0 inside an obstacle or outside the yard)."""
    B = rects.shape[0]
    o, d = ray_origins(rects)
    r = _batched(obs_rects.to(rects), B)
    c = _batched(obs_circles.to(rects), B)
    pg = _batched(poly.to(rects), B)
    yard = torch.stack((pg, pg.roll(-1, 1)), -2)
    t = torch.minimum(ray_segments(o, d, _rect_segments(r)), ray_segments(o, d, yard))
    t = torch.minimum(t, ray_circles(o, d, c))
    blocked = _in_rects(o, r) | ~_in_poly(o, pg)
    return torch.where(blocked, torch.zeros_like(t), t)


def nearest_obstacle(rects, obs_rects, obs_circles, n=9):
    """(point (B, 2), distance (B,), side (B,)) of the obstacle point closest to the rig's spine (inf if none)."""
    B = rects.shape[0]
    c, yaw, hl = rects[..., :2], rects[..., 2], rects[..., 3]
    f = K.fwd(yaw)
    rear = c[:, 1] - hl[:, 1, None] * f[:, 1]
    king = c[:, 1] + hl[:, 1, None] * f[:, 1]
    front = c[:, 0] + hl[:, 0, None] * f[:, 0]
    h = (n + 1) // 2
    w1 = torch.linspace(0, 1, h, device=rects.device)[None, :, None]
    w2 = torch.linspace(0, 1, n - h + 1, device=rects.device)[None, 1:, None]
    spine = torch.cat([rear[:, None] + (king - rear)[:, None] * w1, king[:, None] + (front - king)[:, None] * w2], 1)
    best = rects.new_full((B,), float("inf"))
    pt = rects.new_zeros(B, 2)
    r = _batched(obs_rects.to(rects), B)
    if r.shape[1]:
        q = spine[:, :, None] - r[:, None, :, :2]  # (B, P, R, 2)
        rf, rl = K.fwd(r[..., 2])[:, None], K.left(r[..., 2])[:, None]
        a = (q * rf).sum(-1).clamp(-r[:, None, :, 3], r[:, None, :, 3])
        b = (q * rl).sum(-1).clamp(-r[:, None, :, 4], r[:, None, :, 4])
        cp = r[:, None, :, :2] + a[..., None] * rf + b[..., None] * rl
        dist = (cp - spine[:, :, None]).norm(dim=-1).reshape(B, -1)
        k = dist.argmin(-1)
        best = dist.gather(1, k[:, None])[:, 0]
        pt = cp.reshape(B, -1, 2)[torch.arange(B), k]
    ci = _batched(obs_circles.to(rects), B)
    if ci.shape[1]:
        q = spine[:, :, None] - ci[:, None, :, :2]
        nq = q.norm(dim=-1).clamp(min=1e-6)
        cp = ci[:, None, :, :2] + q / nq[..., None] * ci[:, None, :, 2:3]
        dist = (nq - ci[:, None, :, 2]).clamp(min=0).reshape(B, -1)
        k = dist.argmin(-1)
        dc = dist.gather(1, k[:, None])[:, 0]
        pc = cp.reshape(B, -1, 2)[torch.arange(B), k]
        better = dc < best
        best, pt = torch.where(better, dc, best), torch.where(better[:, None], pc, pt)
    tl = K.left(yaw[:, 1])
    side = torch.sign(((pt - c[:, 1]) * tl).sum(-1))
    return pt, best, side


def ray_features(rects, obs_rects, obs_circles, poly, box_frame):
    """(B, 16) features in RAY_KEYS order (see the module doc)."""
    t = ray_distances(rects, obs_rects, obs_circles, poly).clamp(0, RAY_MAX) / RAY_MAX
    pt, dist, side = nearest_obstacle(rects, obs_rects, obs_circles)
    near = dist < NEAR_MAX
    uv = box_frame(pt)
    zero = torch.zeros_like(dist)
    cols = [torch.where(near, uv[:, 0] / 20, zero), torch.where(near, uv[:, 1] / 20, zero),
            torch.where(near, side, zero), torch.where(near, dist / NEAR_MAX, torch.ones_like(dist))]
    return torch.cat([t, torch.stack(cols, -1)], -1)


def canonical_box_frame(p):
    """Box frame of lofisim.multi's canonical layouts (opening at the origin, into = -z): u = x, depth = -z."""
    return torch.stack((p[..., 0], -p[..., 1]), -1)


def scenario_ray_features(sc, state, params):
    """ray_features for a lofisim.scenario.Scenario (its obstacles, shared or per env, and yard)."""
    return ray_features(sc.rects(state, params), sc.obstacle_rects, sc.obstacle_circles, sc.polygon, sc.box_frame)
