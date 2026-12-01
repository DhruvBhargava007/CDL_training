"""Academy / cutscene scene files (.sbd, version 903) and their placement in the map.

Layout (found by inspection of ATS 1.62 files, items and nodes as in the v906 sector format):
u32 version (903), token map name, u32 (3), int32 x3 scene bbox centre in 1/256 m, f32 x10 kdop (local),
u32 item count, u32 node count, items, nodes, then u32 0 and 8 x 0xFF.

Placement: every scene has a camera point tagged `cutscene` (its pivot). A scene is loaded at a node (an
academy lesson's `map_scene_position_tags` names a cutscene item of the map; nested scenes are loaded by
cutscene items with params `load <cutscene_data name>` or `create ... objects <path>`), and the pivot is
mapped onto that node (translation plus yaw). Verified on Driving Academy "Factory Frenzy": its `start` camera
lands at world (1763.5, 2429.4), where telemetry saw the lesson spawn the truck (~1763, 2422).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from ats_bridge.geometry import wrap
from ats_map.binreader import Reader
from ats_map.defs import parse_sii
from ats_map.sectors import CAMERA_POINT, CUTSCENE, Item, Node, read_item, read_node


class SceneFormatError(ValueError):
    pass


@dataclass
class Scene:
    path: str
    version: int
    center: tuple
    items: list
    nodes: dict

    def pivot(self) -> Node | None:
        for it in self.items:
            if it.type == CAMERA_POINT and "cutscene" in it.data.get("tags", []):
                return self.nodes.get(it.data["node"])
        return None


def parse_sbd(buf: bytes, path: str = "") -> Scene:
    r = Reader(buf)
    version = r.u32()
    if version != 903:
        raise SceneFormatError(f"{path}: unsupported scene version {version} (written for 903)")
    r.u64()
    r.u32()
    center = (r.i32() / 256.0, r.i32() / 256.0, r.i32() / 256.0)
    r.skip(40)
    ni, nn = r.u32(), r.u32()
    items = [read_item(r, True, 906)[0] for _ in range(ni)]
    nodes = {}
    for _ in range(nn):
        n = read_node(r)
        nodes[n.uid] = n
    return Scene(path, version, center, items, nodes)


@dataclass
class Frame:
    """2D placement: scene-local (x, z) -> world, as translation + yaw about the pivot."""
    px: float
    pz: float
    pyaw: float
    wx: float
    wz: float
    wyaw: float

    @property
    def dyaw(self):
        return wrap(self.wyaw - self.pyaw)

    def point(self, x, z):
        d = self.dyaw
        c, s = math.cos(d), math.sin(d)
        # rotate the offset from the pivot by dyaw (same rotation as ats_bridge.geometry.local_to_world)
        dx, dz = x - self.px, z - self.pz
        return self.wx + c * dx + s * dz, self.wz - s * dx + c * dz

    def yaw(self, local_yaw):
        return wrap(local_yaw + self.dyaw)


@dataclass
class PlacedScene:
    scene: Scene
    frame: Frame
    children: list = field(default_factory=list)

    def walk(self):
        yield self
        for c in self.children:
            yield from c.walk()

    def node_world(self, uid):
        n = self.scene.nodes.get(uid)
        if n is None:
            return None
        x, z = self.frame.point(n.x, n.z)
        return x, z, self.frame.yaw(n.yaw)


class SceneLoader:
    def __init__(self, fs):
        self.fs = fs
        self._cut = None
        self.errors: list[str] = []

    def cutscene_paths(self) -> dict:
        if self._cut is None:
            self._cut = {}
            listing = self.fs.listdir("def/camera")
            for f in (listing[1] if listing else []):
                if f.startswith("cutscene") and f.endswith(".sii"):
                    for name, (_, attrs) in parse_sii(self.fs.read(f"def/camera/{f}").decode("utf-8",
                                                                                            "replace")).items():
                        if "objects_path" in attrs:
                            self._cut[name.split(".", 1)[-1]] = attrs["objects_path"]
        return self._cut

    def load(self, path: str) -> Scene:
        return parse_sbd(self.fs.read(path.lstrip("/")), path)

    def place(self, path: str, wx: float, wz: float, wyaw: float, depth: int = 0) -> PlacedScene | None:
        try:
            sc = self.load(path)
        except (FileNotFoundError, SceneFormatError, ValueError) as e:
            self.errors.append(f"{path}: {e}")
            return None
        piv = sc.pivot()
        if piv is None:
            self.errors.append(f"{path}: no 'cutscene' pivot camera point; using bbox centre")
            frame = Frame(sc.center[0], sc.center[2], 0.0, wx, wz, wyaw)
        else:
            frame = Frame(piv.x, piv.z, piv.yaw, wx, wz, wyaw)
        placed = PlacedScene(sc, frame)
        if depth < 4:
            for it in sc.items:
                if it.type != CUTSCENE:
                    continue
                sub = self._subscene(it)
                pose = placed.node_world(it.data["node"])
                if sub and pose:
                    child = self.place(sub, *pose, depth=depth + 1)
                    if child:
                        placed.children.append(child)
        return placed

    def _subscene(self, it: Item):
        params = it.data.get("params", [])
        if len(params) >= 2 and params[0] == "load":
            return self.cutscene_paths().get(params[1])
        if "objects" in params:
            i = params.index("objects")
            if i + 1 < len(params):
                return params[i + 1]
        return None


# ---- academy lessons ---------------------------------------------------------------------------------------
@dataclass
class Lesson:
    unit: str
    title_key: str
    map_path: str
    scenes: list  # [(cutscene name, position tag)]
    start_tag: str | None


def academy_lessons(fs) -> list[Lesson]:
    out = []
    listing = fs.listdir("def/academy/scenario")
    for f in (listing[1] if listing else []):
        if not f.endswith((".sui", ".sii")):
            continue
        units = parse_sii(fs.read(f"def/academy/scenario/{f}").decode("utf-8", "replace"))
        for name, (cls, attrs) in units.items():
            if cls != "academy_scenario":
                continue
            variants = attrs.get("variants") or []
            variants = [variants] if isinstance(variants, str) else variants
            scenes, start = [], None
            for v in variants:
                va = units.get(v, units.get(v.lstrip("."), (None, {})))[1]
                ms = va.get("map_scenes") or []
                tags = va.get("map_scene_position_tags") or []
                ms = [ms] if isinstance(ms, str) else ms
                tags = [tags] if isinstance(tags, str) else tags
                scenes += list(zip(ms, tags))
                start = start or va.get("start_position_tag")
            title = re.sub(r"^@@|@@$", "", attrs.get("map_title", ""))
            out.append(Lesson(name, title, attrs.get("map_path", ""), scenes, start))
    return out


def find_lesson(fs, query: str) -> Lesson:
    """Match by unit name or title key substring (e.g. 'training_course', 'book2.training.course')."""
    q = query.lower().replace(" ", "_")
    ls = academy_lessons(fs)
    hits = [lesson for lesson in ls if q in lesson.unit.lower() or q in lesson.title_key.lower()
            or q.replace("_", ".") in lesson.unit.lower()]
    if not hits:
        raise KeyError(f"no academy lesson matches {query!r}")
    return hits[0]


def lesson_title(fs, lesson: Lesson) -> str:
    try:
        text = fs.read("locale/en_us/academy.sui").decode("utf-8", "replace")
    except FileNotFoundError:
        return lesson.title_key
    m = re.search(r'key\[\]:\s*"' + re.escape(lesson.title_key) + r'"\s*val\[\]:\s*"([^"]*)"', text)
    return m.group(1) if m else lesson.title_key


def map_name_of(map_path: str) -> str:
    """'/map/academy/midwest_town.mbd' -> 'academy/midwest_town'."""
    p = map_path.strip("/")
    p = p.removeprefix("map/")
    return p.removesuffix(".mbd")


def place_lesson(fs, lesson: Lesson, map_items, map_nodes):
    """PlacedScene list for a lesson: each scene at the map cutscene item carrying its position tag."""
    loader = SceneLoader(fs)
    tag_pose = {}
    for it in map_items:
        if it.type == CUTSCENE:
            n = map_nodes.get(it.data["node"])
            if n is not None:
                for t in it.data.get("tags", []):
                    tag_pose.setdefault(t, (n.x, n.z, n.yaw))
    placed = []
    for cut_name, tag in lesson.scenes:
        path = loader.cutscene_paths().get(cut_name)
        pose = tag_pose.get(tag)
        if path is None or pose is None:
            loader.errors.append(f"lesson scene {cut_name} at tag {tag}: not found")
            continue
        ps = loader.place(path, *pose)
        if ps:
            placed.append(ps)
    return placed, loader.errors
