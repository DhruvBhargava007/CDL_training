"""Drivable region around a point from the game's map data: roads, junctions and paved prefab areas, as one polygon.

    from ats_map.drivable import drivable_region
    reg = drivable_region(fs_map_data, defs, areas, x, z, radius, must=[box_corners, ...], seeds=[(x, z), ...])
    reg.polygon      # [(x, z), ...] world, one simple (possibly concave) ring, holes filled
    reg.roads        # [(polyline [(x, z), ...], width m, look token)] road centre lines used

Why: a scenario's yard used to be the depot's paved lot only, so a truck on the road outside it was "outside the
yard" and no route could start there. The region here joins the lot to the roads that reach it, so the route planner
(and the scorer's yard / hard-stop checks, which use the same polygon) accept a truck on the road.

How (pure Python + numpy + contourpy, which matplotlib ships):
- road items (sectors ROAD) as Hermite centre lines between their nodes (same curve as ats_map.extract's curve
  items), width from the road look: template looks are named "us 1-1 country 1" / "us 2-1-2 ..." (lanes left[-centre]
  -right), 4.0 m per lane plus 1 m shoulders; plain looks give road_size_left / right; otherwise 9 m; a divided
  road's median (look road_offset >= 1 m) is painted with the road but returned in DrivableMap.medians as thin rect
  obstacles along the centre line (deploy.auto / deploy.roam add them to the scenario's obstacles);
- prefabs (junctions, company entrances): corridors between each pair of their nodes (10 m wide) and a disc at each
  node, so roads join through junction prefabs;
- prefab map polygons of colour road / light (paved lots, aprons) and the `must` polygons (the slots) are paved
  (academy lessons are not handled here: their trigger polygons do not outline the practice ground cleanly, so
  deploy.auto / deploy.roam keep ats_map's course yard for --lesson);
- all of it is rasterised on a `res` m grid over the query disc; the 4-connected component holding the seeds (the
  slot first) is kept, its holes are filled (medians, buildings: obstacles stay obstacles, they are not cut out), and
  its outline (contourpy at 0.5) is simplified (Douglas-Peucker, `simplify` m) into one ring.
Limits: lane widths are nominal, medians come only from road_offset (not from separate one-way road items), prefab-internal roads are approximated by
node-to-node corridors, terrain-only parking areas without a map polygon are missed (the slot itself is always kept).
"""
from __future__ import annotations

import collections
import itertools
import math
import re
from dataclasses import dataclass, field

import numpy as np

LANE_W, SHOULDER, DEFAULT_ROAD_W, PREFAB_W = 4.0, 1.0, 9.0, 10.0
MIN_MEDIAN = 1.0  # m: narrower gaps between the directions are painted lines, not medians


def median_rects(pts, median, look, inset=0.3):
    """Obstacle dicts (world, lofisim schema + kind / label) covering a divided road's median along its centre line."""
    out = []
    for p, q in itertools.pairwise(pts):
        seg = math.hypot(q[0] - p[0], q[1] - p[1])
        if seg < 0.05:
            continue
        out.append({"type": "rect", "center": [(p[0] + q[0]) / 2, (p[1] + q[1]) / 2],
                    "yaw": math.atan2(-(q[0] - p[0]), -(q[1] - p[1])), "half_length": seg / 2 + 0.2,
                    "half_width": max(median / 2 - inset, 0.2), "kind": "fence", "label": f"road median {look}"})
    return out


@dataclass
class Region:
    polygon: list                     # [(x, z)] world, one ring
    roads: list = field(default_factory=list)
    area_m2: float = 0.0
    cells: int = 0
    res: float = 1.0
    notes: list = field(default_factory=list)

    def contains(self, x, z):
        from matplotlib.path import Path
        return bool(Path(self.polygon).contains_point((x, z)))


# ---- road widths -------------------------------------------------------------------------------------------------
class RoadWidths:
    def __init__(self, defs):
        self.defs, self.cache = defs, {}

    def info(self, look):
        """(total width m including a median, median width m: the non-drivable gap of a divided road, 0 if none)."""
        if look in self.cache:
            return self.cache[look]
        w, med = DEFAULT_ROAD_W, 0.0
        d = None
        try:
            units = self.defs._load("road_look")  # units are named road.<token> (not road_look.<token>)
            d = units.get(f"road.{look}") or units.get(look)
        except Exception:  # noqa: BLE001 - definitions unreadable: nominal width
            d = None
        if d:
            m = re.search(r"(\d+(?:\s*-\s*\d+)+)", d.get("name", ""))  # "us 2-1-2 ...": lanes left-centre-right
            if m:
                w = sum(int(v) for v in re.findall(r"\d+", m.group(1))) * LANE_W + 2 * SHOULDER
            else:
                try:
                    w = float(d.get("road_size_left", 0)) + float(d.get("road_size_right", 0)) or w
                except (TypeError, ValueError):
                    pass
            try:
                med = max(0.0, float(d.get("road_offset", 0) or 0))  # gap between the two directions (divided)
            except (TypeError, ValueError):
                med = 0.0
        self.cache[look] = (max(4.0, min(w + med, 60.0)), med)
        return self.cache[look]

    def __call__(self, look):
        return self.info(look)[0]


def hermite(a, b, length=0.0, step=4.0):
    """Points along the SCS Hermite curve between (x, z, yaw) a and b."""
    ax, az, ayaw = a
    bx, bz, byaw = b
    dist = math.hypot(bx - ax, bz - az)
    L = max(length, dist)
    ta = (-math.sin(ayaw) * L, -math.cos(ayaw) * L)
    tb = (-math.sin(byaw) * L, -math.cos(byaw) * L)
    n = max(1, min(60, int(L / step)))
    pts = []
    for i in range(n + 1):
        t = i / n
        h00, h10, h01, h11 = 2 * t**3 - 3 * t**2 + 1, t**3 - 2 * t**2 + t, -2 * t**3 + 3 * t**2, t**3 - t**2
        pts.append((h00 * ax + h10 * ta[0] + h01 * bx + h11 * tb[0], h00 * az + h10 * ta[1] + h01 * bz + h11 * tb[1]))
    return pts


# ---- raster helpers ----------------------------------------------------------------------------------------------
class Raster:
    def __init__(self, x0, z0, res, nx, nz):
        self.x0, self.z0, self.res, self.nx, self.nz = x0, z0, res, nx, nz
        self.grid = np.zeros((nz, nx), dtype=bool)

    def _window(self, lo_x, hi_x, lo_z, hi_z):
        i0 = max(0, int((lo_x - self.x0) / self.res))
        i1 = min(self.nx, int((hi_x - self.x0) / self.res) + 2)
        j0 = max(0, int((lo_z - self.z0) / self.res))
        j1 = min(self.nz, int((hi_z - self.z0) / self.res) + 2)
        return i0, i1, j0, j1

    def centres(self, i0, i1, j0, j1):
        xs = self.x0 + (np.arange(i0, i1) + 0.5) * self.res
        zs = self.z0 + (np.arange(j0, j1) + 0.5) * self.res
        return np.meshgrid(xs, zs)

    def segment(self, p, q, width):
        h = width / 2
        i0, i1, j0, j1 = self._window(min(p[0], q[0]) - h, max(p[0], q[0]) + h, min(p[1], q[1]) - h,
                                      max(p[1], q[1]) + h)
        if i0 >= i1 or j0 >= j1:
            return
        X, Z = self.centres(i0, i1, j0, j1)
        ex, ez = q[0] - p[0], q[1] - p[1]
        L2 = ex * ex + ez * ez
        t = np.zeros_like(X) if L2 == 0 else np.clip(((X - p[0]) * ex + (Z - p[1]) * ez) / L2, 0, 1)
        d2 = (X - p[0] - t * ex) ** 2 + (Z - p[1] - t * ez) ** 2
        self.grid[j0:j1, i0:i1] |= d2 <= h * h

    def polyline(self, pts, width):
        for p, q in itertools.pairwise(pts):
            self.segment(p, q, width)
        if len(pts) == 1:
            self.segment(pts[0], pts[0], width)

    def polygon(self, poly):
        from matplotlib.path import Path
        xs, zs = [p[0] for p in poly], [p[1] for p in poly]
        i0, i1, j0, j1 = self._window(min(xs), max(xs), min(zs), max(zs))
        if i0 >= i1 or j0 >= j1:
            return
        X, Z = self.centres(i0, i1, j0, j1)
        inside = Path(poly).contains_points(np.stack([X.ravel(), Z.ravel()], -1)).reshape(X.shape)
        self.grid[j0:j1, i0:i1] |= inside

    def cell(self, x, z):
        i, j = int((x - self.x0) / self.res), int((z - self.z0) / self.res)
        return (j, i) if 0 <= i < self.nx and 0 <= j < self.nz else None


def flood(mask, seeds):
    """4-connected component of mask holding any seed cell (j, i) -> bool array."""
    out = np.zeros_like(mask)
    q = collections.deque(s for s in seeds if s is not None and mask[s])
    for s in q:
        out[s] = True
    nz, nx = mask.shape
    while q:
        j, i = q.popleft()
        for jj, ii in ((j + 1, i), (j - 1, i), (j, i + 1), (j, i - 1)):
            if 0 <= jj < nz and 0 <= ii < nx and mask[jj, ii] and not out[jj, ii]:
                out[jj, ii] = True
                q.append((jj, ii))
    return out


def fill_holes(comp):
    """comp with every region not connected to the border filled."""
    border = np.zeros_like(comp)
    border[0, :] = border[-1, :] = True
    border[:, 0] = border[:, -1] = True
    free = ~comp
    seeds = [tuple(s) for s in np.argwhere(free & border)]
    outside = flood(free, seeds)
    return comp | (free & ~outside)


def douglas_peucker(pts, tol):
    if len(pts) < 3:
        return pts
    a, b = np.asarray(pts[0]), np.asarray(pts[-1])
    P = np.asarray(pts)
    ab = b - a
    n = np.hypot(*ab)
    d = np.abs(ab[0] * (P[:, 1] - a[1]) - ab[1] * (P[:, 0] - a[0])) / n if n > 0 else np.hypot(*(P - a).T)
    k = int(np.argmax(d))
    if d[k] <= tol:
        return [pts[0], pts[-1]]
    return douglas_peucker(pts[:k + 1], tol)[:-1] + douglas_peucker(pts[k:], tol)


def outline(comp, r: Raster, simplify):
    import contourpy
    z = np.pad(comp.astype(float), 1)
    gen = contourpy.contour_generator(z=z, line_type=contourpy.LineType.Separate)
    lines = gen.lines(0.5)
    if not lines:
        return []
    ring = max(lines, key=lambda a: len(a))
    # array index (col, row) of the padded grid -> world: cell centre of (row - 1, col - 1)
    pts = [(r.x0 + (c - 1 + 0.5) * r.res, r.z0 + (rr - 1 + 0.5) * r.res) for c, rr in ring]
    if pts[0] == pts[-1]:
        pts = pts[:-1]
    # simplify as two halves so the closed ring keeps its shape
    h = len(pts) // 2
    simp = douglas_peucker(pts[:h + 1], simplify)[:-1] + douglas_peucker(pts[h:] + [pts[0]], simplify)[:-1]
    return [(round(float(x), 3), round(float(z), 3)) for x, z in simp]


# ---- main ---------------------------------------------------------------------------------------------------------
class DrivableMap:
    """The rasterised drivable cells around (x, z) (roads, junction prefabs, paved polygons, `must` polygons),
    built once per map query; region(seeds) gives the outline of the component holding the first seed (cached per
    component, so many slots of one lot cost one outline)."""

    def __init__(self, md, defs, areas, x, z, radius=120.0, must=(), res=1.0, simplify=0.6,
                 paved_kinds=("road", "light"), pad=70.0):
        from ats_map import sectors as S
        R = radius + pad  # slots near the query edge keep their whole lot
        n = int(2 * R / res) + 1
        r = self.r = Raster(x - R, z - R, res, n, n)
        self.simplify, self.roads, self.medians = simplify, [], []
        widths = RoadWidths(defs)

        def near(px, pz, extra=0.0):
            return math.hypot(px - x, pz - z) <= R + extra

        for it in md.items:
            if it.type == S.ROAD:
                a, b = md.nodes.get(it.data["start"]), md.nodes.get(it.data["end"])
                if a is None or b is None or not (near(a.x, a.z, 200) or near(b.x, b.z, 200)):
                    continue
                pts = hermite((a.x, a.z, a.yaw), (b.x, b.z, b.yaw), it.data.get("length", 0.0))
                if not any(near(px, pz, 20) for px, pz in pts):
                    continue
                w, med = widths.info(it.data["look"])
                r.polyline(pts, w)
                self.roads.append((pts, w, it.data["look"]))
                if med >= MIN_MEDIAN:  # divided road: the median is painted (holes are filled) but is an obstacle
                    self.medians += median_rects(pts, med, it.data["look"])
            elif it.type == S.PREFAB:
                ns = [md.nodes.get(u) for u in it.data["nodes"]]
                ns = [q for q in ns if q is not None]
                if not ns or not any(near(q.x, q.z, 60) for q in ns):
                    continue
                for q in ns:
                    r.segment((q.x, q.z), (q.x, q.z), PREFAB_W)
                for i in range(len(ns)):
                    for j in range(i + 1, len(ns)):
                        if math.hypot(ns[i].x - ns[j].x, ns[i].z - ns[j].z) < 80.0:
                            r.segment((ns[i].x, ns[i].z), (ns[j].x, ns[j].z), PREFAB_W)
        for a in areas:
            if a.kind in paved_kinds and len(a.polygon) >= 3:
                r.polygon(a.polygon)
        for p in must:
            r.polygon(list(p))
        self.labels = np.zeros(r.grid.shape, dtype=np.int32)
        self.outlines = {}

    def component(self, pt):
        """Label (> 0) of the component holding world point pt, or 0 (not drivable / outside the raster)."""
        c = self.r.cell(*pt)
        if c is None or not self.r.grid[c]:
            return 0
        if self.labels[c] == 0:
            comp = flood(self.r.grid, [c])
            self.labels[comp] = len(self.outlines) + 1
            filled = fill_holes(comp)
            self.outlines[len(self.outlines) + 1] = (outline(filled, self.r, self.simplify), float(filled.sum()))
        return int(self.labels[c])

    def region(self, seeds):
        """Region of the first seed's component (seeds: world points; later seeds only produce notes when they are
        not connected to it). Empty polygon if the first seed is not on drivable ground."""
        k = self.component(seeds[0])
        notes = []
        if k == 0:
            why = f"({seeds[0][0]:.0f}, {seeds[0][1]:.0f}) is not on drivable ground"
            return Region([], self.roads, 0.0, 0, self.r.res, [why])
        for p in seeds[1:]:
            if self.component(p) != k:
                notes.append(f"({p[0]:.0f}, {p[1]:.0f}) is not connected to the slot by roads / paved areas")
        poly, area = self.outlines[k]
        return Region(poly, self.roads, area * self.r.res ** 2, int(area), self.r.res, notes)


def drivable_region(md, defs, areas, x, z, radius=120.0, must=(), seeds=(), res=1.0, simplify=0.6,
                    paved_kinds=("road", "light")):
    """One-shot DrivableMap(...).region(seeds or [centre of must[0], (x, z)])."""
    dm = DrivableMap(md, defs, areas, x, z, radius, must, res, simplify, paved_kinds)
    pts = list(seeds)
    if not pts and must:
        m = list(must[0])
        pts = [(sum(q[0] for q in m) / len(m), sum(q[1] for q in m) / len(m))]
    return dm.region(pts + [(x, z)])
