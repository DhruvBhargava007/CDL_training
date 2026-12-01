"""Find parking/docking slots, static obstacles and drivable areas around a world point from the game files.

Sources (all in SCS world x, z; yaw in the repo convention, forward = (-sin yaw, -cos yaw)):
- slots: prefab spawn points of trailer/unload/parking types (company depots, truck stops, dealers), company
  item "spots" (custom depots), and academy lesson parking triggers (`parking` tagged trigger polygons);
- obstacles: model and sign items (also inside compounds and academy scenes) as oriented rectangles from the
  .pmg bounding box; small round signs (cones) as circles; curve items (fences, walls, barriers) as chains of thin
  rectangles along the curve;
- areas: prefab map polygons (`road` = paved/drivable, `light`/`dark`/`green` = other surfaces such as building
  footprints and grass) and academy course boundaries (`end` trigger polygons).

What the game data does not give: the painted parking lines (they are part of prefab meshes) and collision
shapes of prefab-embedded buildings; buildings inside depots are approximated by the prefab's non-road map
polygons. Slot width/length from spawn points are nominal (a spawn point is one pose).
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

from ats_bridge.geometry import local_to_world, wrap
from ats_map import sectors as S
from ats_map.defs import Defs
from ats_map.geom import min_area_rect, polygon_area
from ats_map.kinds import classify
from ats_map.models import ModelBoxes
from ats_map.prefabs import SLOT_TYPES, SPAWN_TYPES, PpdFormatError, parse_ppd, place_prefab
from ats_map.scenes import find_lesson, map_name_of, place_lesson

DEFAULT_SLOT_WIDTH = 3.7  # m, like scenarios/alley_dock_v1.yaml
DEFAULT_SLOT_LENGTH = 18.0  # m, a 53 ft trailer + margin
# model/curve names (from the .pmd file name) with one of these underscore-separated tokens are not obstacles:
# ground decals, terrain pieces (rail beds), power lines and cables
EXCLUDE_TOKENS = {"decal", "terrain", "wire", "wires", "cable", "cables"}
# map polygon colours that stand for buildings / non-drivable footprints inside prefabs
BUILDING_COLORS = {"dark"}


def excluded(desc: str | None) -> bool:
    name = (desc or "").rsplit("/", 1)[-1].lower().replace(".pmd", "")
    return any(t in EXCLUDE_TOKENS for t in name.split("_"))


def spawn_slot(rear_x, rear_z, yaw, kind, source, length=DEFAULT_SLOT_LENGTH, width=DEFAULT_SLOT_WIDTH):
    """Slot from a spawn pose. Prefab spawn points of depots sit at the dock face (checked on
    ut_general_warehouse_big: the unload points lie on the warehouse wall with the trailers facing away), i.e. at
    the trailer's rear; the slot extends `length` forward from there."""
    f = (-math.sin(yaw), -math.cos(yaw))
    return Slot((rear_x + f[0] * length / 2, rear_z + f[1] * length / 2), yaw, length, width, kind, source)


@dataclass
class Slot:
    center: tuple  # (x, z) world
    yaw: float  # heading of a trailer parked in the slot (its front points to fwd(yaw))
    length: float
    width: float
    kind: str
    source: str
    nominal_size: bool = True  # True: width/length are defaults, not read from the game
    polygon: list | None = None  # world corners if the game gives the outline (academy triggers)

    def corners(self):
        f = (-math.sin(self.yaw), -math.cos(self.yaw))
        lft = (-math.cos(self.yaw), math.sin(self.yaw))
        cx, cz = self.center
        hl, hw = self.length / 2, self.width / 2
        return [(cx + sl * hl * f[0] + sw * hw * lft[0], cz + sl * hl * f[1] + sw * hw * lft[1])
                for sl, sw in ((1, 1), (1, -1), (-1, -1), (-1, 1))]


@dataclass
class Obstacle:
    type: str  # rect | circle
    center: tuple
    yaw: float = 0.0
    half_length: float = 0.0
    half_width: float = 0.0
    radius: float = 0.0
    height: float = 0.0
    label: str = ""
    source: str = ""

    @property
    def kind(self):
        """building | cone | fence | trailer | pole | prop (ats_map.kinds.classify)."""
        return classify(self.label, self.source, self.type, self.half_length, self.half_width, self.radius)

    def schema(self, ndigits=3):
        """Scenario obstacle dict (lofisim.scenario schema) plus `kind` and `label` (display only)."""
        c = [round(self.center[0], ndigits), round(self.center[1], ndigits)]
        extra = {"kind": self.kind, "label": self.label.split(" (")[0]}
        if self.type == "circle":
            return {"type": "circle", "center": c, "radius": round(self.radius, ndigits), **extra}
        return {"type": "rect", "center": c, "yaw": round(wrap(self.yaw), 5),
                "half_length": round(self.half_length, ndigits), "half_width": round(self.half_width, ndigits),
                **extra}

    def reach(self):
        return self.radius if self.type == "circle" else math.hypot(self.half_length, self.half_width)


@dataclass
class Area:
    kind: str  # road | light | dark | green | boundary
    polygon: list
    source: str


@dataclass
class MapExtract:
    map_name: str
    at: tuple
    radius: float
    slots: list = field(default_factory=list)
    obstacles: list = field(default_factory=list)
    areas: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    counts: dict = field(default_factory=dict)


class Extractor:
    def __init__(self, fs, min_height=0.25, max_bottom=4.2, cone_max=0.8):
        self.fs = fs
        self.defs = Defs(fs)
        self.boxes = ModelBoxes(fs)
        self._ppd: dict = {}
        self.min_height = min_height  # lower objects (decals, painted markings, kerbs) are not obstacles
        self.max_bottom = max_bottom  # objects whose underside is higher (signs on poles' boards, cables) skip
        self.cone_max = cone_max  # round objects up to this footprint become circles
        self._maps: dict = {}  # map name -> sectors.MapData (loaded sectors accumulate)

    # ---- helpers -----------------------------------------------------------------------------------------
    def ppd(self, token):
        d = self.defs.get("prefab", token)
        path = d.get("prefab_desc") if d else None
        if not path:
            return None, None
        if path not in self._ppd:
            try:
                self._ppd[path] = parse_ppd(self.fs.read(path.lstrip("/")))
            except (FileNotFoundError, PpdFormatError, ValueError):
                self._ppd[path] = None
        return self._ppd[path], path

    def model_obstacle(self, kind, token, x, z, yaw, scale=(1.0, 1.0, 1.0), source=""):
        desc = self.defs.model_desc(kind, token)
        if excluded(desc):
            return None
        box = self.boxes.get(desc)
        if box is None:
            return None
        sx, sy, sz = (abs(v) for v in scale)
        (x0, y0, z0), (x1, y1, z1) = box.lo, box.hi
        h = (y1 - y0) * sy
        if h < self.min_height or y0 * sy > self.max_bottom:
            return None
        lx, lz = (x0 + x1) / 2 * scale[0], (z0 + z1) / 2 * scale[2]
        cx, cz = local_to_world(x, z, yaw, lx, lz)
        hw, hl = (x1 - x0) / 2 * sx, (z1 - z0) / 2 * sz
        if hw <= 0.01 or hl <= 0.01:
            return None
        label = f"{kind}.{token}"
        name = (desc or "").rsplit("/", 1)[-1].replace(".pmd", "")
        if max(hw, hl) * 2 <= self.cone_max and abs(hw - hl) < 0.25 * max(hw, hl):
            return Obstacle("circle", (cx, cz), radius=max(hw, hl), height=h, label=f"{label} {name}",
                            source=source)
        return Obstacle("rect", (cx, cz), yaw, hl, hw, height=h, label=f"{label} {name}", source=source)

    def curve_obstacles(self, token, a, b, length, source=""):
        """Chain of thin rects along the Hermite curve between nodes a and b (sectors.Node or (x, z, yaw))."""
        desc = self.defs.model_desc("curve", token)
        if excluded(desc):
            return []
        box = self.boxes.get(desc)
        if box is None:
            return []
        h = box.size[1]
        if h < self.min_height or box.lo[1] > self.max_bottom:
            return []
        width = max(box.size[0], 0.2)
        ax, az, ayaw = a
        bx, bz, byaw = b
        dist = math.hypot(bx - ax, bz - az)
        if dist < 0.1:
            return []
        L = max(length, dist)
        ta = (-math.sin(ayaw) * L, -math.cos(ayaw) * L)
        tb = (-math.sin(byaw) * L, -math.cos(byaw) * L)
        n = max(1, min(40, int(L / 4.0)))
        pts = []
        for i in range(n + 1):
            t = i / n
            h00, h10, h01, h11 = 2 * t**3 - 3 * t**2 + 1, t**3 - 2 * t**2 + t, -2 * t**3 + 3 * t**2, t**3 - t**2
            pts.append((h00 * ax + h10 * ta[0] + h01 * bx + h11 * tb[0], h00 * az + h10 * ta[1] + h01 * bz
                        + h11 * tb[1]))
        out = []
        name = (desc or "").rsplit("/", 1)[-1].replace(".pmd", "")
        for p, q in itertools.pairwise(pts):
            seg = math.hypot(q[0] - p[0], q[1] - p[1])
            if seg < 0.05:
                continue
            yaw = math.atan2(-(q[0] - p[0]), -(q[1] - p[1]))
            out.append(Obstacle("rect", ((p[0] + q[0]) / 2, (p[1] + q[1]) / 2), yaw, seg / 2, width / 2,
                                height=h, label=f"curve.{token} {name}", source=source))
        return out

    # ---- main ----------------------------------------------------------------------------------------------
    def extract(self, x, z, radius=120.0, map_name="usa", lesson=None, curves=True) -> MapExtract:
        ex = MapExtract(map_name, (x, z), radius)
        md = self._maps.get(map_name)  # sector reads are cached: repeat / roaming queries only load new sectors
        if md is None:
            md = self._maps[map_name] = S.MapData(self.fs, map_name)
        if not md.available:
            raise FileNotFoundError(f"map/{map_name} not found in the game archives")
        md.load_near(x, z, radius)
        ex.notes += md.errors

        def near(px, pz, extra=0.0):
            return math.hypot(px - x, pz - z) <= radius + extra

        counts = {}

        def bump(k, n=1):
            counts[k] = counts.get(k, 0) + n

        prefab_by_uid = {}
        for it in md.items:
            if it.type == S.PREFAB:
                prefab_by_uid[it.uid] = it

        # prefabs: spawn-point slots and map polygons
        for it in md.items:
            if it.type != S.PREFAB:
                continue
            n0 = md.nodes.get(it.data["nodes"][0]) if it.data["nodes"] else None
            if n0 is None or not near(n0.x, n0.z, 400.0):
                continue
            ppd, path = self.ppd(it.data["model"])
            if ppd is None:
                continue
            pl = place_prefab(it.data, ppd, md.nodes)
            if pl is None:
                continue
            short = path.rsplit("/", 1)[-1].replace(".ppd", "")
            if pl.residual > 1.0:
                ex.notes.append(f"prefab {short}: node residual {pl.residual:.2f} m (placement doubtful)")
            for sp in ppd.spawn_points:
                name = SPAWN_TYPES.get(sp.type, f"type{sp.type}")
                if name not in SLOT_TYPES:
                    continue
                rx, rz = pl.point(sp.pos[0], sp.pos[2])
                if not near(rx, rz):
                    continue
                ex.slots.append(spawn_slot(rx, rz, pl.yaw(sp.yaw), name, f"prefab {short}"))
                bump("slots_prefab")
            for color, _road_over, ring in ppd.polygons():
                poly = [pl.point(px, pz) for px, pz in ring]
                if not any(near(px, pz, 60.0) for px, pz in poly):
                    continue
                ex.areas.append(Area(color, poly, f"prefab {short}"))
                bump(f"areas_{color}")
                if color in BUILDING_COLORS:  # (the roadOver paint bit is set on buildings too)
                    cx, cz, yaw, hl, hw = min_area_rect(poly)
                    fill = abs(polygon_area(poly)) / max(4 * hl * hw, 1e-9)
                    ex.obstacles.append(Obstacle("rect", (cx, cz), yaw, hl, hw, label=f"map polygon {color} "
                                                 f"(fill {fill:.2f})", source=f"prefab {short}"))
                    bump("obstacles_prefab_polygon")

        # company spots (custom depots: nodes with flags, placed in the map)
        for it in md.items:
            if it.type != S.COMPANY:
                continue
            for uid, flags in it.data.get("spots", []):
                n = md.nodes.get(uid)
                if n is None or not near(n.x, n.z):
                    continue
                if any(math.hypot(n.x - sl.center[0] + DEFAULT_SLOT_LENGTH / 2 * -math.sin(sl.yaw),
                                  n.z - sl.center[1] + DEFAULT_SLOT_LENGTH / 2 * -math.cos(sl.yaw)) < 1.0
                       for sl in ex.slots if sl.nominal_size):
                    continue  # the same pose as a prefab spawn point
                ex.slots.append(spawn_slot(n.x, n.z, n.yaw, "company_spot", f"company {it.data.get('overlay')} "
                                           f"(flags {flags:#x})"))
                bump("slots_company")

        # models / signs (top level and in compounds), curves
        def handle(it, nodes, source):
            if it.type in (S.MODEL, S.SIGN):
                n = nodes.get(it.data["node"])
                if n is None or not near(n.x, n.z, 30.0):
                    return
                kind = "model" if it.type == S.MODEL else "sign"
                ob = self.model_obstacle(kind, it.data["model"], n.x, n.z, n.yaw, it.data.get("scale", (1, 1, 1)),
                                         source)
                if ob is not None and near(*ob.center, ob.reach()):
                    ex.obstacles.append(ob)
                    bump(f"obstacles_{kind}")
            elif it.type == S.CURVE and curves:
                a, b = nodes.get(it.data["start"]), nodes.get(it.data["end"])
                if a is None or b is None or not (near(a.x, a.z, 60.0) or near(b.x, b.z, 60.0)):
                    return
                for tok in it.data.get("models", []):
                    obs = [o for o in self.curve_obstacles(tok, (a.x, a.z, a.yaw), (b.x, b.z, b.yaw), 0.0, source)
                           if near(*o.center, o.reach())]
                    ex.obstacles += obs
                    bump("obstacles_curve", len(obs))

        for it in md.items:
            if it.type == S.COMPOUND:
                for ch in it.data["children"]:
                    handle(ch, md.nodes, "map compound")
            else:
                handle(it, md.nodes, "map")

        # academy lesson overlay
        if lesson:
            les = find_lesson(self.fs, lesson)
            if map_name_of(les.map_path) != map_name:
                ex.notes.append(f"lesson {les.unit} uses map {les.map_path}, not {map_name}")
            placed, errs = place_lesson(self.fs, les, md.items, md.nodes)
            ex.notes += errs
            for root in placed:
                for ps in root.walk():
                    self._scene_items(ps, ex, near, bump)

        ex.counts = counts
        return ex

    def marker_slot(self, token, x, z, yaw, source):
        """Slot from an academy parking marker (mover model drawn on the ground, e.g. aca_0f002 'parking truck
        trailer 01 aca', 3.3 x 23 m): the painted box. The marker extends forward (-z) from its node."""
        d = self.defs.get("mover", token)
        if not d or "parking" not in d.get("mover_name", ""):
            return None
        box = self.boxes.get(d.get("model_desc"))
        if box is None or box.size[2] < 5.0:
            return None
        (x0, _, z0), (x1, _, z1) = box.lo, box.hi
        cx, cz = local_to_world(x, z, yaw, (x0 + x1) / 2, (z0 + z1) / 2)
        slot = Slot((cx, cz), yaw, z1 - z0, x1 - x0, "academy_parking", f"{source} marker {token}",
                    nominal_size=False)
        slot.polygon = slot.corners()
        return slot

    def _scene_items(self, ps, ex, near, bump):
        sc = ps.scene
        src = f"scene {sc.path.rsplit('/', 1)[-1]}"
        markers = []
        for it in sc.items:
            if it.type == S.MOVER and it.data.get("nodes"):
                p = ps.node_world(it.data["nodes"][0])
                slot = p and self.marker_slot(it.data["model"], *p, src)
                if slot and near(*slot.center):
                    markers.append(slot)
        ex.slots += markers
        bump("slots_academy", len(markers))
        for it in sc.items:
            if it.type in (S.MODEL, S.SIGN):
                p = ps.node_world(it.data["node"])
                if p is None or not near(p[0], p[1], 30.0):
                    continue
                kind = "model" if it.type == S.MODEL else "sign"
                ob = self.model_obstacle(kind, it.data["model"], p[0], p[1], p[2], it.data.get("scale", (1, 1, 1)),
                                         src)
                if ob is not None and near(*ob.center, ob.reach()):
                    ex.obstacles.append(ob)
                    bump(f"obstacles_scene_{kind}")
            elif it.type == S.CURVE:
                a, b = ps.node_world(it.data["start"]), ps.node_world(it.data["end"])
                if a is None or b is None or not (near(a[0], a[1], 60.0) or near(b[0], b[1], 60.0)):
                    continue
                for tok in it.data.get("models", []):
                    obs = [o for o in self.curve_obstacles(tok, a, b, 0.0, src) if near(*o.center, o.reach())]
                    ex.obstacles += obs
                    bump("obstacles_scene_curve", len(obs))
            elif it.type == S.TRIGGER:
                pts = [ps.node_world(u) for u in it.data["nodes"]]
                pts = [p for p in pts if p is not None]
                tags = it.data.get("tags", [])
                acts = [a for a, _ in it.data.get("actions", [])]
                if len(pts) < 3:
                    continue
                poly = [(p[0], p[1]) for p in pts]
                if "parking" in tags and "trigger" in tags:
                    if markers:
                        continue  # the painted marker gives the slot; the trigger is its tolerance zone
                    params = [p for _, ps_ in it.data.get("actions", []) for p in ps_]
                    if any("_180" in p for p in params):
                        continue  # the reversed-orientation twin of the same slot
                    slot = slot_from_polygon(poly, pts[0][2], "academy_parking", src)
                    if near(*slot.center):
                        ex.slots.append(slot)
                        bump("slots_academy")
                elif "end" in tags or "sc_end" in acts or "sr_fail_path" in acts:
                    ex.areas.append(Area("boundary" if "sc_end" in acts else "path", poly, src))
                    bump("areas_scene")


def slot_from_polygon(poly, node_yaw, kind, source) -> Slot:
    """Oriented slot from a 4-corner trigger polygon; heading = the trigger node's yaw snapped to the long axis."""
    cx = sum(p[0] for p in poly) / len(poly)
    cz = sum(p[1] for p in poly) / len(poly)
    # long axis from the longest edge
    best = None
    for p, q in zip(poly, poly[1:] + poly[:1]):
        d = math.hypot(q[0] - p[0], q[1] - p[1])
        if best is None or d > best[0]:
            best = (d, math.atan2(-(q[0] - p[0]), -(q[1] - p[1])))
    axis = best[1]
    # parked heading: the axis direction closest to the trigger node yaw
    yaw = axis if abs(wrap(axis - node_yaw)) <= math.pi / 2 else wrap(axis + math.pi)
    f = (-math.sin(yaw), -math.cos(yaw))
    lft = (-math.cos(yaw), math.sin(yaw))
    us = [(p[0] - cx) * f[0] + (p[1] - cz) * f[1] for p in poly]
    vs = [(p[0] - cx) * lft[0] + (p[1] - cz) * lft[1] for p in poly]
    length, width = max(us) - min(us), max(vs) - min(vs)
    mu, mv = (max(us) + min(us)) / 2, (max(vs) + min(vs)) / 2
    center = (cx + mu * f[0] + mv * lft[0], cz + mu * f[1] + mv * lft[1])
    return Slot(center, yaw, length, width, kind, source, nominal_size=False, polygon=list(poly))


def extract(fs, x, z, radius=120.0, map_name="usa", lesson=None, **kw) -> MapExtract:
    return Extractor(fs, **kw).extract(x, z, radius, map_name, lesson)
