"""Map sector (.base / .aux) parser for ATS 1.5x-1.62 (sector file version 907; 906 tolerated).

Layouts are ported from truckermudgeon/maps `sector-parser.ts` (itself derived from dariowouters/ts-map templates
and sk-zk/map-docs). Items have no length field, so every item type that can occur must be decoded to skip it;
an unknown type raises SectorFormatError (the caller then reports which sector could not be read).

Sector file: u32 version, token game id, u32 pad, u32 n items, items, u32 n nodes, nodes, u32 n, u64 uids.
Item: u32 type, u64 uid, float3 x3 (bounding data), f32 pad, u32 flags, u8 view distance, then the type body.
Node: u64 uid, int32 x3 position in 1/256 m (x, y=up, z), float4 rotation quaternion (w, x, y, z),
u64 backward item, u64 forward item, u32 flags.

Coordinates: SCS world space, Y up, same frame as telemetry `truck.world.placement` (x, z).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

from ats_map.binreader import Reader

SECTOR_SIZE = 4000.0  # m; sector file sec{X:+05d}{Z:+05d} covers [X*S, (X+1)*S) x [Z*S, (Z+1)*S)


class SectorFormatError(ValueError):
    pass


# item type ids (sector file)
TERRAIN, BUILDING, ROAD, PREFAB, MODEL, COMPANY, SERVICE, CUT_PLANE, MOVER = 1, 2, 3, 4, 5, 6, 7, 8, 9
NO_WEATHER, CITY, HINGE, MAP_OVERLAY, FERRY, SOUND, GARAGE, CAMERA_POINT = 11, 12, 13, 18, 19, 21, 22, 23
TRIGGER, FUEL_PUMP, SIGN, BUS_STOP, TRAFFIC_RULE, BEZIER_PATCH, COMPOUND = 34, 35, 36, 37, 38, 39, 40
TRAJECTORY, MAP_AREA, FAR_MODEL, CURVE, CAMERA_PATH, CUTSCENE, HOOKUP, VISIBILITY_AREA, GATE = range(41, 50)
TYPE_NAMES = {v: k.lower() for k, v in globals().items() if k.isupper() and isinstance(v, int) and k not in
              ("SECTOR_SIZE",)}


@dataclass
class Node:
    uid: int
    x: float
    y: float
    z: float
    rot: tuple  # quaternion (w, x, y, z)
    backward: int = 0
    forward: int = 0
    flags: int = 0

    @property
    def yaw(self) -> float:
        """Heading of the node's forward axis (-Z local) as yaw, same convention as telemetry heading:
        yaw = atan2(-dir_x, -dir_z) (0 = facing -Z / north, +pi/2 = facing -X / west)."""
        dx, _, dz = quat_rotate(self.rot, (0.0, 0.0, -1.0))
        return math.atan2(-dx, -dz)


@dataclass
class Item:
    type: int
    uid: int
    flags: int
    data: dict = field(default_factory=dict)

    @property
    def type_name(self):
        return TYPE_NAMES.get(self.type, str(self.type))


@dataclass
class Sector:
    version: int
    items: list
    nodes: dict  # uid -> Node


def quat_rotate(q, v):
    w, x, y, z = q
    vx, vy, vz = v
    # t = 2 * cross(q.xyz, v); v' = v + w t + cross(q.xyz, t)
    tx = 2 * (y * vz - z * vy)
    ty = 2 * (z * vx - x * vz)
    tz = 2 * (x * vy - y * vx)
    return (vx + w * tx + (y * tz - z * ty), vy + w * ty + (z * tx - x * tz), vz + w * tz + (x * ty - y * tx))


# ---- per-type bodies ---------------------------------------------------------------------------------------
def _quad_info(r: Reader):
    r.arr(lambda: (r.u64(), r.u16()), counter="u16")  # materials
    r.arr(r.u32, counter="u16")  # colors
    r.u16(), r.u16()
    r.arr(r.u32)  # storage
    r.skip(16 * r.u32())  # offsets: u16 x, u16 y, float3
    r.skip(16 * r.u32())  # normals


def _veg_spheres(r: Reader):
    r.skip(20 * r.u32())


def _terrain(r):
    d = {"start": r.u64(), "end": r.u64()}
    r.skip(12 * 2 + 4 + 4 + 4)
    r.skip(3 * 10)  # railings: token + u16
    for _ in range(2):
        r.skip(2 + 8 + 4 + 8 + 4)
        r.skip(3 * (8 + 2 + 1 + 1 + 2 + 2))
        r.skip(4)
    _veg_spheres(r)
    _quad_info(r)
    _quad_info(r)
    r.skip(32)
    return d


def _building(r):
    d = {"scheme": r.token(), "look": r.token(), "start": r.u64(), "end": r.u64()}
    r.skip(12)
    r.skip(4 * r.u32())
    return d


def _road(r):
    r.skip(4)
    d = {"look": r.token()}
    r.skip(8 * 8)
    r.skip(8 + 4 + 8 + 4)
    r.skip(8 * 3)
    r.skip(3 * (8 + 2 + 8 + 2))
    r.skip(8)
    d["start"], d["end"] = r.u64(), r.u64()
    d["length"] = r.f32()
    return d


def _prefab(r):
    d = {"model": r.token(), "variant": r.token(), "parts": r.arr(r.token), "nodes": r.arr(r.u64),
         "connected": r.arr(r.u64)}
    r.u64()
    d["origin"] = r.u16()
    r.skip(12 * len(d["nodes"]))
    r.u64()
    return d


def _model(r):
    d = {"model": r.token(), "look": r.token(), "variant": r.token(), "add_parts": r.arr(r.token),
         "node": r.u64(), "scale": r.f3()}
    r.skip(8 + 4 + 4)
    return d


def _company(r):
    d = {"city": r.token(), "prefab": r.u64(), "overlay": r.token(), "node": r.u64()}
    d["spots"] = r.arr(lambda: (r.u64(), r.u32()))
    return d


def _service(r):
    d = {"node": r.u64(), "prefab": r.u64()}
    r.arr(r.u64)
    return d


def _uids(r):
    return {"nodes": r.arr(r.u64)}


def _mover(r):
    r.arr(r.u64)
    d = {"model": r.token()}
    r.skip(16 + 12 + 4)
    r.arr(r.f32)
    d["nodes"] = r.arr(r.u64)
    return d


def _no_weather(r):
    r.skip(12 + 16)
    return {"node": r.u64()}


def _city(r):
    d = {"name": r.token(), "width": r.f32(), "height": r.f32(), "node": r.u64()}
    return d


def _hinge(r):
    d = {"model": r.token()}
    r.u64()
    d["node"] = r.u64()
    r.skip(8)
    return d


def _overlay(r):
    return {"name": r.token(), "node": r.u64()}


def _ferry(r):
    d = {"port": r.token(), "prefab": r.u64(), "node": r.u64()}
    r.skip(12)
    return d


def _garage(r):
    d = {"city": r.token()}
    r.u32()
    d["node"], d["prefab"] = r.u64(), r.u64()
    r.arr(r.u64)
    return d


def _camera_point(r):
    return {"tags": r.arr(r.token), "node": r.u64()}


def _trigger(r):
    d = {"tags": r.arr(r.token), "nodes": r.arr(r.u64), "actions": []}
    for _ in range(r.u32()):
        action = r.token()
        has_override = r.i32()
        r.skip(4 * max(has_override, 0))
        params = []
        if has_override >= 0:
            params = r.arr(r.str64)
            r.arr(r.u64)
            r.skip(8)
        d["actions"].append((action, params))
    if len(d["nodes"]) == 1:
        d["radius"] = r.f32()
    return d


def _fuel_pump(r):
    d = {"node": r.u64(), "prefab": r.u64()}
    r.arr(r.u64)
    return d


def _sign(r):
    d = {"model": r.token(), "node": r.u64()}
    r.skip(16)
    r.skip(24 * r.u8())
    if r.str64():
        for _ in range(r.u32()):
            r.u64()
            flags = r.u8()
            if flags & 1:
                r.skip(2)
            if flags & 2:
                r.skip(8)
        for _ in range(r.u32()):
            r.u32(), r.u64()
            for _ in range(r.u32()):
                kind = r.u16()
                r.u32()
                if kind == 1:
                    r.skip(1)
                elif kind in (2, 3, 4):
                    r.skip(4)
                elif kind == 5:
                    r.str64()
                elif kind == 6:
                    r.skip(8)
                else:
                    raise SectorFormatError(f"sign attribute kind {kind}")
    return d


def _bus_stop(r):
    return {"city": r.token(), "prefab": r.u64(), "node": r.u64()}


def _traffic_rule(r):
    r.arr(r.u64)
    d = {"nodes": r.arr(r.u64), "rule": r.token()}
    r.skip(4)
    return d


def _bezier(r):
    r.skip(16 * 12 + 4)
    d = {"node": r.u64()}
    r.skip(4 + 3 * 11)
    _veg_spheres(r)
    _quad_info(r)
    return d


def _trajectory(r):
    d = {"nodes": r.arr(r.u64)}
    r.u64()
    r.skip(28 * r.u32())
    d["checkpoints"] = r.arr(lambda: (r.token(), r.token()))
    d["tags"] = r.arr(r.token)
    return d


def _map_area(r):
    d = {"nodes": r.arr(r.u64), "color": r.u32()}
    return d


def _far_model(r):
    r.skip(8)
    r.skip(20 * r.u32())
    r.arr(r.u64)
    return {"nodes": r.arr(r.u64)}


def _curve(r, version=907):
    if version <= 906:
        # v906 (academy map): model token first, one subcurve record, no trailing base-curve offsets
        # (layout found by inspection of map/academy/midwest_town).
        model = r.token()
        d = {"start": r.u64(), "end": r.u64(), "models": [model]}
        r.skip(16 + 4 + 4 + 12 + 8 + 4 + 4 + 32)
        r.skip(4 * r.u32())
        return d
    d = {"start": r.u64(), "end": r.u64()}
    r.skip(16 + 4)
    mask = r.u32()
    models = []
    for _ in range((mask).bit_count()):
        models.append(r.token())
        r.skip(4 + 4 + 4 + 4 + 4 + 8 + 4 + 4 + 8 * 4)
        r.skip(4 * r.u32())
        r.skip(4 * 5)
    d["models"] = models
    return d


def _camera_path(r):
    r.arr(r.u64)
    d = {"nodes": r.arr(r.u64)}
    r.arr(r.u64)
    r.arr(r.u64)
    r.skip(40 * r.u32())
    r.skip(4)
    return d


def _cutscene(r):
    d = {"tags": r.arr(r.token), "node": r.u64(), "params": []}
    for _ in range(r.u32()):
        r.arr(r.u32)
        d["params"] += r.arr(r.str64)
        r.arr(r.u64)
        r.skip(8)
    return d


def _hookup(r):
    return {"name": r.str64(), "node": r.u64()}


def _visibility(r):
    d = {"node": r.u64()}
    r.skip(8)
    r.arr(r.u64)
    return d


def _gate(r):
    d = {"model": r.token(), "nodes": r.arr(r.u64)}
    for _ in range(2):
        r.str64()
        r.i32()
    return d


BODIES = {
    TERRAIN: _terrain, BUILDING: _building, ROAD: _road, PREFAB: _prefab, MODEL: _model, COMPANY: _company,
    SERVICE: _service, CUT_PLANE: _uids, MOVER: _mover, NO_WEATHER: _no_weather, CITY: _city, HINGE: _hinge,
    MAP_OVERLAY: _overlay, FERRY: _ferry, GARAGE: _garage, CAMERA_POINT: _camera_point, TRIGGER: _trigger,
    FUEL_PUMP: _fuel_pump, SIGN: _sign, BUS_STOP: _bus_stop, TRAFFIC_RULE: _traffic_rule, BEZIER_PATCH: _bezier,
    TRAJECTORY: _trajectory, MAP_AREA: _map_area, FAR_MODEL: _far_model, CURVE: _curve,
    CAMERA_PATH: _camera_path, CUTSCENE: _cutscene, HOOKUP: _hookup, VISIBILITY_AREA: _visibility, GATE: _gate,
}


def read_node(r: Reader) -> Node:
    uid = r.u64()
    x, y, z = r.i32(), r.i32(), r.i32()
    rot = r.f4()
    back, fwd, flags = r.u64(), r.u64(), r.u32()
    return Node(uid, x / 256.0, y / 256.0, z / 256.0, rot, back, fwd, flags)


def read_item(r: Reader, allow_compound=True, version=907) -> tuple[Item, list]:
    start = r.pos
    typ = r.u32()
    uid = r.u64()
    r.skip(36 + 4)
    flags = r.u32()
    r.u8()
    if typ == COMPOUND and allow_compound:
        node = r.u64()
        children = [read_item(r, False, version)[0] for _ in range(r.u32())]
        cnodes = [read_node(r) for _ in range(r.u32())]
        return Item(typ, uid, flags, {"node": node, "children": children}), cnodes
    body = BODIES.get(typ)
    if body is None:
        raise SectorFormatError(f"unknown item type {typ} at byte {start}")
    data = body(r, version) if typ == CURVE else body(r)
    return Item(typ, uid, flags, data), []


def parse_sector(buf: bytes) -> Sector:
    r = Reader(buf)
    version = r.u32()
    if version not in (906, 907):
        raise SectorFormatError(f"unsupported sector version {version} (parser written for 907, ATS 1.62)")
    r.u64()
    r.u32()
    items, nodes = [], {}
    for _ in range(r.u32()):
        it, cnodes = read_item(r, True, version)
        items.append(it)
        for n in cnodes:
            nodes.setdefault(n.uid, n)
    for _ in range(r.u32()):
        n = read_node(r)
        nodes[n.uid] = n
    r.arr(r.u64)
    if r.pos != len(buf):
        raise SectorFormatError(f"sector parse ended at {r.pos} of {len(buf)} bytes")
    return Sector(version, items, nodes)


SECTOR_RE = re.compile(r"^sec([+-]\d{4})([+-]\d{4})\.(base|aux)$")


def sector_name(ix: int, iz: int) -> str:
    return f"sec{ix:+05d}{iz:+05d}"


def sectors_near(x: float, z: float, radius: float):
    """Sector indices (ix, iz) whose square intersects the disc."""
    x0, x1 = math.floor((x - radius) / SECTOR_SIZE), math.floor((x + radius) / SECTOR_SIZE)
    z0, z1 = math.floor((z - radius) / SECTOR_SIZE), math.floor((z + radius) / SECTOR_SIZE)
    return [(i, j) for i in range(x0, x1 + 1) for j in range(z0, z1 + 1)]


class MapData:
    """Items and nodes of the sectors around a point, loaded from a FileSystem for one map (e.g. 'usa' or
    'academy/midwest_town'). Nodes referenced across sector borders are found because all loaded sectors share
    one node table; load a margin of neighbouring sectors when working near a border."""

    def __init__(self, fs, map_name="usa"):
        self.fs = fs
        self.map_name = map_name
        self.items: list[Item] = []
        self.nodes: dict[int, Node] = {}
        self.loaded: set = set()
        self.errors: list[str] = []
        listing = fs.listdir(f"map/{map_name}")
        self.available = set(listing[1]) if listing else set()

    def load(self, ix, iz):
        key = (ix, iz)
        if key in self.loaded:
            return
        self.loaded.add(key)
        name = sector_name(ix, iz)
        for ext in ("base", "aux"):
            fn = f"{name}.{ext}"
            if fn not in self.available:
                continue
            try:
                sec = parse_sector(self.fs.read(f"map/{self.map_name}/{fn}"))
            except (SectorFormatError, IndexError, ValueError) as e:  # struct.error is a ValueError subclass
                self.errors.append(f"{fn}: {e}")
                continue
            self.items += sec.items
            self.nodes.update(sec.nodes)

    def load_near(self, x, z, radius):
        for ix, iz in sectors_near(x, z, radius + 200.0):
            self.load(ix, iz)
        return self

    def all_items(self):
        """Top-level items plus compound children."""
        for it in self.items:
            yield it
            if it.type == COMPOUND:
                yield from it.data["children"]
