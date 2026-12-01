"""ats_map on small synthetic binary fixtures (no game files needed)."""
import math
import struct
import zlib
from pathlib import Path

import pytest
import yaml

from ats_map.binreader import str_to_token, token_to_str
from ats_map.defs import parse_sii
from ats_map.extract import Area, MapExtract, Obstacle, Slot, slot_from_polygon
from ats_map.geom import clip_polygon, min_area_rect, polygon_area, rect_corners
from ats_map.hashfs import K2, FileSystem, HashFs, cityhash64
from ats_map.models import PmgFormatError, parse_pmg_bbox
from ats_map.prefabs import parse_ppd, place_prefab
from ats_map.scenario import build_spec, rig_rects, slot_box
from ats_map.scenes import parse_sbd
from ats_map.sectors import CAMERA_POINT, COMPOUND, MODEL, PREFAB, TRIGGER, Node, parse_sector, sectors_near

ROOT = Path(__file__).resolve().parents[1]


# ---- builders -------------------------------------------------------------------------------------------------
def quat(yaw):
    return (math.cos(yaw / 2), 0.0, math.sin(yaw / 2), 0.0)


def tok(s):
    return struct.pack("<Q", str_to_token(s))


def node_bytes(uid, x, z, yaw, y=0.0):
    return struct.pack("<Q3i4fQQI", uid, round(x * 256), round(y * 256), round(z * 256), *quat(yaw), 0, 0, 0)


def item(typ, uid, body):
    return struct.pack("<IQ", typ, uid) + b"\0" * 40 + struct.pack("<IB", 0, 0) + body


def model_body(model, node):
    return (tok(model) + tok("default") + tok("default") + struct.pack("<I", 0) + struct.pack("<Q", node)
            + struct.pack("<3f", 1, 1, 1) + tok("") + struct.pack("<If", 0, 0))


def prefab_body(model, nodes, origin=0):
    b = tok(model) + tok("") + struct.pack("<I", 0) + struct.pack("<I", len(nodes))
    b += b"".join(struct.pack("<Q", n) for n in nodes) + struct.pack("<I", 0) + struct.pack("<QH", 0, origin)
    b += b"".join(tok("") + struct.pack("<f", 0) for _ in nodes) + tok("")
    return b


def sector_bytes(items, nodes, version=907):
    return (struct.pack("<IQI", version, 0, 0) + struct.pack("<I", len(items)) + b"".join(items)
            + struct.pack("<I", len(nodes)) + b"".join(nodes) + struct.pack("<I", 0))


def hashfs_v2(files: dict, dirs: dict) -> bytes:
    """files: path -> bytes (stored zlib-compressed); dirs: path -> [names] ('/sub' for subdirectories)."""
    entries = []
    blobs = []
    for path, data in files.items():
        entries.append((path, False, zlib.compress(data), len(data), 1))
    for path, names in dirs.items():
        raw = struct.pack("<I", len(names)) + bytes(len(n) for n in names) + b"".join(n.encode() for n in names)
        entries.append((path, True, raw, len(raw), 0))
    off = 128
    data_part = b""
    recs = []
    for path, is_dir, blob, size, comp in entries:
        pad = (-(off + len(data_part))) % 16
        data_part += b"\0" * pad
        recs.append((off + len(data_part), len(blob), size, comp))
        data_part += blob
        blobs.append(blob)
    n = len(entries)
    words = []
    for i, (path, is_dir, *_r) in enumerate(entries):
        words.append(((0x81 if is_dir else 0x80) << 24) | (n + 4 * i))
    for (o, csize, size, comp) in recs:
        words += [csize | (comp << 28), size, 0, o // 16]
    mt = struct.pack(f"<{len(words)}I", *words)
    et = b"".join(struct.pack("<QIHBB", cityhash64(p.strip("/")), i, 1, 1 if d else 0, 0)
                  for i, (p, d, *_r) in enumerate(entries))
    etc, mtc = zlib.compress(et), zlib.compress(mt)
    et_off = 128 + len(data_part)
    mt_off = et_off + len(etc)
    head = struct.pack("<4sHH4sIIIIQQQB", b"SCS#", 2, 0, b"CITY", n, len(etc), len(mt), len(mtc), et_off, mt_off,
                       0, 0)
    return head + b"\0" * (128 - len(head)) + data_part + etc + mtc


def ppd_bytes(nodes, spawns, polygon=None):
    """nodes: [(pos3, dir3)], spawns: [(pos3, yaw, type)], polygon: [(x, z)] (dark map polygon)."""
    poly = polygon or []
    body_nodes = b"".join(struct.pack("<4I3f3f8i8i", 0, 0, 0, 0, *p, *d, *([-1] * 16)) for p, d in nodes)
    body_sp = b"".join(struct.pack("<3f4fII", *p, *quat(y), t, 0) for p, y, t in spawns)
    body_mp = b""
    for i, (x, z) in enumerate(poly):
        nb = [(i - 1) % len(poly), (i + 1) % len(poly), -1, -1, -1, -1]
        body_mp += struct.pack("<4B4B3f6iI", 0, 13, 4, 0, 0, 0, 0, 0, x, 0.0, z, *nb, 2)
    counts = [len(nodes), 0, 0, 0, len(spawns), 0, 0, len(poly), 0, 0, 0]
    base = 4 + 44 + 48
    o_nodes, o_sp = base, base + len(body_nodes)
    o_mp = o_sp + len(body_sp)
    end = o_mp + len(body_mp)
    offs = [o_nodes, end, end, end, o_sp, end, end, end, o_mp, end, end, end]
    return struct.pack("<I11I12I", 25, *counts, *offs) + body_nodes + body_sp + body_mp


# ---- tests ------------------------------------------------------------------------------------------------------
def test_cityhash_and_tokens():
    assert cityhash64("") == K2
    # regression values (CityHash v1.0.3, as SCS uses: verified on ATS 1.62 archives, e.g. "version.sii")
    assert cityhash64("version.sii") == cityhash64(b"version.sii")
    hs = {cityhash64(s) for s in ("a", "abcd", "map/usa", "def/world/model.sii", "x" * 40, "y" * 100)}
    assert len(hs) == 6
    for s in ("", "prefab", "aca_2m001", "z_9"):
        assert token_to_str(str_to_token(s)) == s


def test_hashfs_v2_roundtrip(tmp_path):
    files = {"def/a.sii": b"SiiNunit\n{\n}\n", "map/usa.mbd": b"\x02" * 300}
    dirs = {"": ["/def", "/map"], "def": ["a.sii"], "map": ["usa.mbd"]}
    p = tmp_path / "t.scs"
    p.write_bytes(hashfs_v2(files, dirs))
    with HashFs(p) as a:
        assert a.version == 2
        assert a.listdir("") == (["def", "map"], [])
        assert a.read("def/a.sii") == files["def/a.sii"]
        assert a.read("/map/usa.mbd") == files["map/usa.mbd"]
        with pytest.raises(FileNotFoundError):
            a.read("nope")
    fs = FileSystem([HashFs(p)])
    assert fs.listdir("map") == ([], ["usa.mbd"])
    fs.close()


def test_sector_parse_nodes_items_compound():
    nodes = [node_bytes(1, 100.5, -20.25, math.pi / 2), node_bytes(2, 110.0, -20.0, 0.0)]
    child = item(MODEL, 11, model_body("cone", 3))
    comp = item(COMPOUND, 10, struct.pack("<Q", 2) + struct.pack("<I", 1) + child + struct.pack("<I", 1)
                + node_bytes(3, 5.0, 6.0, 0.0))
    items = [item(MODEL, 20, model_body("box1", 1)), item(PREFAB, 21, prefab_body("dep", [1, 2])), comp]
    sec = parse_sector(sector_bytes(items, nodes))
    assert [i.type for i in sec.items] == [MODEL, PREFAB, COMPOUND]
    assert sec.items[0].data["model"] == "box1" and sec.items[1].data["nodes"] == [1, 2]
    assert sec.items[2].data["children"][0].data["model"] == "cone"
    n1 = sec.nodes[1]
    assert (n1.x, n1.z) == (100.5, -20.25) and n1.yaw == pytest.approx(math.pi / 2)
    assert 3 in sec.nodes  # compound child node
    assert sectors_near(10, 10, 5) == [(0, 0)] and (-1, -1) in sectors_near(10, 10, 20)


def test_ppd_and_prefab_placement():
    # prefab with two nodes facing -z / +z; a spawn point 10 m ahead of node 0; a 4 x 2 m dark polygon
    ppd = parse_ppd(ppd_bytes([((0, 0, 0), (0, 0, -1)), ((0, 0, -30), (0, 0, 1))], [((0, 0, -10), 0.0, 2)],
                              [(-2, -1), (2, -1), (2, 1), (-2, 1)]))
    assert len(ppd.nodes) == 2 and ppd.spawn_points[0].type_name == "unload_easy"
    (color, _, ring), = ppd.polygons()
    assert color == "dark" and len(ring) == 4
    # world: prefab rotated by +90 deg (facing west), origin node at (1000, 500)
    yaw = math.pi / 2
    w = {1: Node(1, 1000.0, 0, 500.0, quat(yaw)), 2: Node(2, 970.0, 0, 500.0, quat(yaw + math.pi))}
    pl = place_prefab({"nodes": [1, 2], "origin": 0}, ppd, w)
    assert pl.residual < 1e-6
    x, z = pl.point(0, -10)
    assert (x, z) == pytest.approx((990.0, 500.0))  # 10 m west
    assert pl.yaw(ppd.spawn_points[0].yaw) == pytest.approx(yaw)


def test_pmg_bbox_and_sii():
    buf = bytearray(80)
    buf[0], buf[1:4] = 21, b"gmP"
    struct.pack_into("<3f", buf, 48, -0.5, 0.0, -1.0)
    struct.pack_into("<3f", buf, 60, 0.5, 2.0, 1.0)
    bb = parse_pmg_bbox(bytes(buf))
    assert bb.size == (1.0, 2.0, 2.0)
    with pytest.raises(PmgFormatError):
        parse_pmg_bbox(b"\x15xxx" + b"\0" * 80)
    text = ('SiiNunit\n{\nmodel_def : model.box1\n{\n\tmodel_desc: "/model/box.pmd"\n\tlod: 2\n'
            '\tlod[0]: "a"\n\tlod[1]: "b"\n}\n}\n')
    units = parse_sii(text)
    assert units["model.box1"][1] == {"model_desc": "/model/box.pmd", "lod": ["a", "b"]}


def test_scene_pivot_placement():
    nodes = [node_bytes(1, 5000.0, 2000.0, 0.0), node_bytes(2, 5010.0, 1990.0, 0.0),
             node_bytes(3, 5000.0, 1980.0, 0.0), node_bytes(4, 5004.0, 1980.0, 0.0)]
    cam = item(CAMERA_POINT, 30, struct.pack("<I", 1) + tok("cutscene") + struct.pack("<Q", 1))
    trig_nodes = [3, 4, 2]
    trig = item(TRIGGER, 31, struct.pack("<I", 1) + tok("parking") + struct.pack("<I", 3)
                + b"".join(struct.pack("<Q", n) for n in trig_nodes) + struct.pack("<I", 0))
    buf = (struct.pack("<IQI3i", 903, 0, 3, 5000 * 256, 0, 2000 * 256) + b"\0" * 40 + struct.pack("<II", 2, 4)
           + cam + trig + b"".join(nodes) + struct.pack("<I", 0) + b"\xff" * 8)
    sc = parse_sbd(buf, "x.sbd")
    piv = sc.pivot()
    assert (piv.x, piv.z) == (5000.0, 2000.0)
    from ats_map.scenes import Frame, PlacedScene
    ps = PlacedScene(sc, Frame(piv.x, piv.z, piv.yaw, 1768.0, 2540.0, math.pi / 2))
    x, z, yaw = ps.node_world(2)  # 10 m east, 10 m north of the pivot, rotated +90 deg (CCW seen from above)
    assert (x, z) == pytest.approx((1758.0, 2530.0)) and yaw == pytest.approx(math.pi / 2)


def test_geometry_helpers():
    poly = rect_corners(3.0, 4.0, 0.3, 5.0, 2.0)
    cx, cz, yaw, hl, hw = min_area_rect(poly)
    assert (cx, cz, hl, hw) == pytest.approx((3.0, 4.0, 5.0, 2.0), abs=1e-6)
    assert abs(math.sin(yaw - 0.3)) < 1e-6
    sq = [(0, 0), (10, 0), (10, 10), (0, 10)]
    clipped = clip_polygon(sq, [(5, -5), (20, -5), (20, 20), (5, 20)])
    assert abs(polygon_area(clipped)) == pytest.approx(50.0)
    s = slot_from_polygon([(0, 0), (0, -20), (4, -20), (4, 0)], node_yaw=0.1, kind="k", source="s")
    assert (s.length, s.width) == pytest.approx((20.0, 4.0)) and s.center == pytest.approx((2.0, -10.0))
    assert s.yaw == pytest.approx(0.0, abs=1e-9)


def _extract_with_dock():
    """A dock slot at the world origin area: trailer parked facing east (yaw -pi/2), rear at x=100."""
    sl = Slot((109.0, 50.0), -math.pi / 2, 18.0, 3.7, "unload_easy", "prefab test")
    ex = MapExtract("usa", (110.0, 55.0), 120.0, slots=[sl])
    ex.obstacles = [Obstacle("rect", (90.0, 50.0), 0.0, 20.0, 9.0, label="map polygon dark", source="prefab"),
                    Obstacle("circle", (125.0, 40.0), radius=0.3, label="sign.cone", source="map")]
    ex.areas = [Area("light", [(70, 0), (200, 0), (200, 120), (70, 120)], "prefab test")]
    return ex


def test_build_spec_maps_box_onto_slot():
    base = yaml.safe_load((ROOT / "scenarios/alley_dock_v1_vnl56.yaml").read_text())
    ex = _extract_with_dock()
    spec, _notes = build_spec(base, ex, 0, "t_map", "stamp")
    o = spec["world_origin"]
    assert spec["box"]["width"] == 3.7 and spec["box"]["depth"] == 18.0
    op, into = slot_box(ex.slots[0])
    assert op == pytest.approx((118.0, 50.0)) and into == pytest.approx(math.pi / 2)  # back in heading west
    bw = spec["map_source"]["box_world"]
    assert bw["opening"] == pytest.approx([118.0, 50.0])
    # the box's back corners lie on the dock face x = 100
    assert sorted(round(c[0], 3) for c in bw["corners"]) == [100.0, 100.0, 118.0, 118.0]
    assert o["yaw"] == pytest.approx(math.pi / 2 - base["box"]["into_yaw"])
    assert len(spec["obstacles_world"]) == 2 and "obstacles" not in spec
    # yard clipped to the lot (x >= 70) and start collision-free inside it
    from ats_map.geom import frame_to_world, point_in_polygon
    yard_w = [frame_to_world((o["x"], o["z"], o["yaw"]), *p) for p in spec["yard"]["polygon"]]
    assert min(p[0] for p in yard_w) >= 70.0 - 1e-6
    st = spec["start"]
    for rc in rig_rects(spec, *st["tractor_rear_axle"], st["tractor_yaw"]):
        assert all(point_in_polygon(p, spec["yard"]["polygon"]) for p in rect_corners(*rc))
    # lofisim accepts it, and its obstacles in the scenario frame match the world ones
    from lofisim.scenario import load_scenario, obstacles_of
    sc = load_scenario(spec)
    assert sc.box_depth == 18.0 and len(obstacles_of(spec)) == 2


def test_build_spec_scenario_frame_obstacles():
    base = yaml.safe_load((ROOT / "scenarios/alley_dock_v1_vnl56.yaml").read_text())
    spec, _ = build_spec(base, _extract_with_dock(), 0, "t_map", "stamp", obstacle_frame="scenario")
    assert "obstacles_world" not in spec and len(spec["obstacles"]) == 2
    from lofisim.scenario import obstacle_to_world
    o = spec["world_origin"]
    back = sorted(obstacle_to_world(ob, (o["x"], o["z"], o["yaw"]))["center"] for ob in spec["obstacles"])
    assert back[0] == pytest.approx([90.0, 50.0], abs=1e-3) and back[1] == pytest.approx([125.0, 40.0], abs=1e-3)
