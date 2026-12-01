"""Top-down matplotlib preview of an extraction (world x right, world z down = map north up)."""
from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon

AREA_STYLE = {"road": ("#d9d9d9", 0.6), "light": ("#c8b98f", 0.5), "dark": ("#7f7f7f", 0.5),
              "green": ("#a9d18e", 0.5), "boundary": ("none", 1.0), "path": ("none", 1.0)}


def rect_corners(cx, cz, yaw, hl, hw):
    f = (-math.sin(yaw), -math.cos(yaw))
    lft = (-math.cos(yaw), math.sin(yaw))
    return [(cx + a * hl * f[0] + b * hw * lft[0], cz + a * hl * f[1] + b * hw * lft[1])
            for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))]


def draw(ex, path, title=None, chosen=None, scenario=None, show_slot_ids=True):
    fig, ax = plt.subplots(figsize=(10, 10))
    for a in ex.areas:
        col, alpha = AREA_STYLE.get(a.kind, ("#eeeeee", 0.5))
        if a.kind in ("boundary", "path"):
            ax.add_patch(Polygon(a.polygon, closed=True, fill=False, ec="#9467bd" if a.kind == "boundary"
                                 else "#bcbd22", lw=1, ls="--"))
        else:
            ax.add_patch(Polygon(a.polygon, closed=True, fc=col, ec="#555555", lw=0.4, alpha=alpha))
    for o in ex.obstacles:
        if o.type == "circle":
            ax.add_patch(Circle(o.center, max(o.radius, 0.15), fc="#ff7f0e", ec="none", alpha=0.9))
        else:
            ax.add_patch(Polygon(rect_corners(*o.center, o.yaw, o.half_length, o.half_width), closed=True,
                                 fc="#d62728", ec="#7f0000", lw=0.3, alpha=0.55))
    for i, s in enumerate(ex.slots):
        poly = s.polygon or s.corners()
        ax.add_patch(Polygon(poly, closed=True, fill=False, ec="#1f77b4", lw=2.0 if i == chosen else 1.0,
                             ls="-" if not s.nominal_size else ":"))
        f = (-math.sin(s.yaw), -math.cos(s.yaw))
        ax.arrow(s.center[0], s.center[1], f[0] * s.length * 0.35, f[1] * s.length * 0.35, width=0.15,
                 head_width=1.0, color="#1f77b4", length_includes_head=True)
        if show_slot_ids:
            ax.text(s.center[0], s.center[1], str(i), color="white", fontsize=7, ha="center", va="center",
                    bbox={"boxstyle": "circle,pad=0.15", "fc": "#1f77b4", "ec": "none"})
    if scenario is not None:
        yard, box_poly, start = scenario
        ax.add_patch(Polygon(yard, closed=True, fill=False, ec="#2ca02c", lw=2))
        ax.add_patch(Polygon(box_poly, closed=True, fill=False, ec="#17becf", lw=2.5))
        if start:
            sx, sz, syaw = start
            ax.plot([sx], [sz], "o", color="#2ca02c")
            ax.arrow(sx, sz, -math.sin(syaw) * 6, -math.cos(syaw) * 6, width=0.3, color="#2ca02c")
    x, z = ex.at
    ax.plot([x], [z], "k+", ms=14, mew=2)
    r = ex.radius
    ax.set_xlim(x - r, x + r)
    ax.set_ylim(z + r, z - r)  # world +z is south: draw north up
    ax.set_aspect("equal")
    ax.set_xlabel("world x [m] (east)")
    ax.set_ylabel("world z [m] (south, down)")
    ax.grid(alpha=0.3)
    ax.set_title(title or f"{ex.map_name} at ({x:.0f}, {z:.0f}): {len(ex.slots)} slots, "
                 f"{len(ex.obstacles)} obstacles")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
