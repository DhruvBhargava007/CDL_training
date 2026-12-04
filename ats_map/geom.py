"""Small 2D geometry helpers (pure Python): hulls, min-area rectangles, polygon clipping, frame changes."""
from __future__ import annotations

import math


def polygon_area(poly):
    """Signed area (shoelace)."""
    a = 0.0
    for (x0, z0), (x1, z1) in zip(poly, poly[1:] + poly[:1]):
        a += x0 * z1 - x1 * z0
    return a / 2


def convex_hull(points):
    pts = sorted({(float(x), float(z)) for x, z in points})
    if len(pts) <= 2:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def min_area_rect(points):
    """Minimum-area enclosing rectangle -> (cx, cz, yaw, half_length, half_width) in the repo yaw convention
    (half_length along fwd(yaw) = (-sin yaw, -cos yaw)); half_length >= half_width."""
    hull = convex_hull(points)
    if len(hull) < 3:
        xs, zs = [p[0] for p in points], [p[1] for p in points]
        return ((min(xs) + max(xs)) / 2, (min(zs) + max(zs)) / 2, 0.0, max((max(zs) - min(zs)) / 2, 0.01),
                max((max(xs) - min(xs)) / 2, 0.01))
    best = None
    for p, q in zip(hull, hull[1:] + hull[:1]):
        ex, ez = q[0] - p[0], q[1] - p[1]
        n = math.hypot(ex, ez)
        if n < 1e-9:
            continue
        ux, uz = ex / n, ez / n
        us = [x * ux + z * uz for x, z in hull]
        vs = [-x * uz + z * ux for x, z in hull]
        area = (max(us) - min(us)) * (max(vs) - min(vs))
        if best is None or area < best[0]:
            best = (area, ux, uz, us, vs)
    _, ux, uz, us, vs = best
    mu, mv = (max(us) + min(us)) / 2, (max(vs) + min(vs)) / 2
    cx, cz = mu * ux - mv * uz, mu * uz + mv * ux
    hu, hv = (max(us) - min(us)) / 2, (max(vs) - min(vs)) / 2
    if hu >= hv:
        yaw = math.atan2(-ux, -uz)
        return cx, cz, yaw, hu, hv
    yaw = math.atan2(uz, -ux)  # direction (-uz, ux)
    return cx, cz, yaw, hv, hu


def clip_polygon(subject, clip):
    """Sutherland-Hodgman: subject polygon clipped by a convex clip polygon (any orientation)."""
    if polygon_area(clip) < 0:
        clip = clip[::-1]
    out = list(subject)
    for a, b in zip(clip, clip[1:] + clip[:1]):
        if not out:
            break

        def inside(p, a=a, b=b):
            return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= 0

        def cut(p, q, a=a, b=b):
            dx, dz = q[0] - p[0], q[1] - p[1]
            ex, ez = b[0] - a[0], b[1] - a[1]
            den = dx * ez - dz * ex
            if abs(den) < 1e-12:
                return q
            t = ((a[0] - p[0]) * ez - (a[1] - p[1]) * ex) / den
            return (p[0] + t * dx, p[1] + t * dz)

        inp, out = out, []
        for i, q in enumerate(inp):
            p = inp[i - 1]
            if inside(q):
                if not inside(p):
                    out.append(cut(p, q))
                out.append(q)
            elif inside(p):
                out.append(cut(p, q))
    return out


def point_in_polygon(pt, poly):
    x, z = pt
    inside = False
    for (x0, z0), (x1, z1) in zip(poly, poly[1:] + poly[:1]):
        if (z0 > z) != (z1 > z):
            xi = x0 + (z - z0) * (x1 - x0) / (z1 - z0)
            if x < xi:
                inside = not inside
    return inside


def rect_corners(cx, cz, yaw, hl, hw):
    f = (-math.sin(yaw), -math.cos(yaw))
    lft = (-math.cos(yaw), math.sin(yaw))
    return [(cx + a * hl * f[0] + b * hw * lft[0], cz + a * hl * f[1] + b * hw * lft[1])
            for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))]


def world_to_frame(origin, x, z):
    """Inverse of ats_bridge.geometry.local_to_world with origin (ox, oz, yaw)."""
    ox, oz, yaw = origin
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dz = x - ox, z - oz
    return c * dx - s * dz, s * dx + c * dz


def frame_to_world(origin, px, pz):
    ox, oz, yaw = origin
    c, s = math.cos(yaw), math.sin(yaw)
    return ox + c * px + s * pz, oz - s * px + c * pz
