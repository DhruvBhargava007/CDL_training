"""Prefab descriptors (.ppd, version 25 in ATS 1.62) and prefab placement in the world.

Layout after truckermudgeon/maps `prefab-ppd-parser.ts` (from mwl4/ConverterPIX, SCS Blender Tools and
dariowouters/ts-map): u32 version, 11 u32 counts (nodes, nav curves, signs, semaphores, spawn points, terrain
points, terrain point variants, map points, trigger points, intersections, nav nodes), then 12 u32 offsets
(nodes, nav curves, signs, semaphores, spawn points, terrain point positions, terrain point normals, terrain
variants, map points, trigger points, intersections, nav nodes).

Node (104 B): u32 x4, float3 pos, float3 direction, i32 input lanes[8], i32 output lanes[8].
Spawn point (36 B): float3 pos, float4 rotation quaternion (w, x, y, z), u32 type, u32 unknown.
Map point (48 B): u8 x4 visual flags (byte 1 = size | offset << 4; byte 2 = paint bits roadOver, light, dark, green),
u8 x4 nav flags, float3 pos, i32 neighbours[6], u32 neighbour count. Size nibble 13 = polygon vertex.

Placement: the item's node list starts at the prefab's origin node: world node nodes[k] corresponds to ppd node
(origin + k) % n. The prefab-to-world transform is the 2D rigid motion taking ppd node `origin` (position,
direction) onto the world node (position, yaw). `PrefabPlacement.residual` checks the other nodes.
"""
from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field

from ats_bridge.geometry import local_to_world, wrap
from ats_map.sectors import quat_rotate


class PpdFormatError(ValueError):
    pass


# spawn point types (SCS Blender Tools consts.py; maps constants.ts)
SPAWN_TYPES = {
    0: "none", 1: "trailer_pos", 2: "unload_easy", 3: "gas", 4: "service", 5: "truck_stop", 6: "weight_station",
    7: "truck_dealer", 8: "hotel", 9: "custom", 10: "parking", 11: "task", 12: "meet", 13: "company_pos",
    14: "garage_pos", 15: "buy_pos", 16: "recruitment", 17: "camera_point", 18: "bus_station",
    19: "unload_medium", 20: "unload_hard", 21: "unload_rigid", 22: "weight_cat", 23: "company_unload",
    24: "trailer_spawn", 25: "long_trailer_pos",
}
#: spawn types that mark a place where a trailer is parked / delivered (candidate docking slots)
SLOT_TYPES = {"trailer_pos", "unload_easy", "unload_medium", "unload_hard", "unload_rigid", "company_unload",
              "trailer_spawn", "long_trailer_pos", "parking"}
MAP_COLORS = {0: "road", 1: "light", 2: "dark", 3: "green"}


def yaw_of_dir(dx, dz):
    """Repo yaw convention (ats_bridge.geometry): forward = (-sin yaw, -cos yaw)."""
    return math.atan2(-dx, -dz)


def yaw_of_quat(q):
    dx, _, dz = quat_rotate(q, (0.0, 0.0, -1.0))
    return yaw_of_dir(dx, dz)


@dataclass
class PpdNode:
    pos: tuple
    dir: tuple

    @property
    def yaw(self):
        return yaw_of_dir(self.dir[0], self.dir[2])


@dataclass
class SpawnPoint:
    pos: tuple
    rot: tuple
    type: int

    @property
    def type_name(self):
        return SPAWN_TYPES.get(self.type, f"type{self.type}")

    @property
    def yaw(self):
        return yaw_of_quat(self.rot)


@dataclass
class MapPoint:
    pos: tuple
    neighbours: list
    polygon: bool
    color: str
    road_over: bool


@dataclass
class Ppd:
    version: int
    nodes: list
    spawn_points: list
    map_points: list
    trigger_points: list = field(default_factory=list)

    def polygons(self):
        """Closed map polygons (lists of xz points, prefab space) with their colour: connected components of the
        polygon map points, ordered by walking neighbours."""
        idx = [i for i, m in enumerate(self.map_points) if m.polygon]
        seen, out = set(), []
        for i in idx:
            if i in seen:
                continue
            ring, cur, prev = [], i, None
            while cur is not None and cur not in seen:
                seen.add(cur)
                m = self.map_points[cur]
                ring.append((m.pos[0], m.pos[2]))
                nxt = [n for n in m.neighbours if 0 <= n < len(self.map_points) and n != prev
                       and self.map_points[n].polygon]
                prev, cur = cur, (next((n for n in nxt if n not in seen), None))
            if len(ring) >= 3:
                out.append((self.map_points[i].color, self.map_points[i].road_over, ring))
        return out


def parse_ppd(buf: bytes) -> Ppd:
    if len(buf) < 92:
        raise PpdFormatError("ppd too short")
    version = struct.unpack_from("<I", buf, 0)[0]
    if version != 25:
        raise PpdFormatError(f"unsupported ppd version {version} (parser written for 25, ATS 1.62)")
    (n_nodes, _, _, _, n_spawn, _, _, n_map, n_trig, _, _) = struct.unpack_from("<11I", buf, 4)
    offs = struct.unpack_from("<12I", buf, 48)
    nodes = []
    for i in range(n_nodes):
        o = offs[0] + 104 * i
        pos = struct.unpack_from("<3f", buf, o + 16)
        d = struct.unpack_from("<3f", buf, o + 28)
        nodes.append(PpdNode(pos, d))
    spawns = []
    for i in range(n_spawn):
        o = offs[4] + 36 * i
        pos = struct.unpack_from("<3f", buf, o)
        rot = struct.unpack_from("<4f", buf, o + 12)
        typ = struct.unpack_from("<I", buf, o + 28)[0]
        spawns.append(SpawnPoint(pos, rot, typ))
    mps = []
    for i in range(n_map):
        o = offs[8] + 48 * i
        size_off, paint = buf[o + 1], buf[o + 2]
        pos = struct.unpack_from("<3f", buf, o + 8)
        nb = struct.unpack_from("<6i", buf, o + 20)
        cnt = struct.unpack_from("<I", buf, o + 44)[0]
        color = "light" if paint & 2 else "dark" if paint & 4 else "green" if paint & 8 else "road"
        mps.append(MapPoint(pos, list(nb[:min(cnt, 6)]), (size_off & 0x0F) == 13, color, bool(paint & 1)))
    trig = []
    for i in range(n_trig):
        o = offs[9] + 48 * i
        trig.append(struct.unpack_from("<3f", buf, o + 28))
    return Ppd(version, nodes, spawns, mps, trig)


@dataclass
class PrefabPlacement:
    """2D rigid transform prefab space -> world (x, z) plus yaw offset."""
    ox: float  # world position of the prefab-space origin
    oz: float
    dyaw: float
    residual: float = 0.0  # max distance between transformed ppd nodes and their world nodes (m)

    def point(self, px, pz):
        return local_to_world(self.ox, self.oz, self.dyaw, px, pz)

    def yaw(self, local_yaw):
        return wrap(local_yaw + self.dyaw)


def place_prefab(item_data: dict, ppd: Ppd, nodes: dict) -> PrefabPlacement | None:
    """item_data: sectors prefab item data (nodes, origin); nodes: uid -> sectors.Node."""
    uids = item_data["nodes"]
    n = len(ppd.nodes)
    if not uids or n == 0 or len(uids) != n:
        return None
    origin = item_data.get("origin", 0) % n
    w0 = nodes.get(uids[0])
    if w0 is None:
        return None
    p0 = ppd.nodes[origin]
    # ppd node direction and world node yaw share the same sense (checked: all 257 multi-node prefabs of five
    # usa sectors fit with residual < 0.5 m without a flip).
    dyaw = wrap(w0.yaw - p0.yaw)
    c, s = math.cos(dyaw), math.sin(dyaw)
    px, pz = p0.pos[0], p0.pos[2]
    pl = PrefabPlacement(w0.x - (c * px + s * pz), w0.z - (-s * px + c * pz), dyaw)
    for k, uid in enumerate(uids):
        wn = nodes.get(uid)
        if wn is not None:
            q = ppd.nodes[(origin + k) % n].pos
            x, z = pl.point(q[0], q[2])
            pl.residual = max(pl.residual, math.hypot(x - wn.x, z - wn.z))
    return pl
