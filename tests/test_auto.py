"""deploy.auto pipeline: obstacle kinds, world obstacles in the scorer / live map, the box-frame sweep library
(lofisim.sweeps) and the one-command flow offline (in-process fake ATS; never the game's ports)."""
import math
import os
from pathlib import Path

import pytest
import torch
import yaml

from ats_bridge import livemap as LM
from ats_bridge.scorer import Rig, Scorer, scenario_obstacles
from ats_map.kinds import classify, kind_of
from deploy import auto as A
from deploy import roam as R
from lofisim import scenario as S
from lofisim import sweeps as SW
from lofisim.route import Grid

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "scenarios/alley_dock_v1_vnl56.yaml"
ORIGIN = (1500.0, -800.0, 0.3)


def synth_spec(obstacles=True, origin=ORIGIN, **box):
    """Standard 3.7 x 18 m slot (the trained layout) anchored in the world, with game-like world obstacles."""
    spec = yaml.safe_load(BASE.read_text())
    spec["name"] = "synthetic_auto"
    spec["world_origin"] = {"x": origin[0], "z": origin[1], "yaw": origin[2]}
    spec["box"].update(box)
    scen = [{"type": "rect", "center": [7.5, -9.0], "yaw": 0.0, "half_length": 8.1, "half_width": 1.3,
             "kind": "trailer"},
            {"type": "rect", "center": [0.0, -24.0], "yaw": 1.5708, "half_length": 20.0, "half_width": 3.5,
             "kind": "building"},
            {"type": "circle", "center": [24.0, 16.0], "radius": 0.35, "kind": "pole"},
            {"type": "circle", "center": [-20.0, 10.0], "radius": 0.17, "label": "sign.aca traffic_cone_01"}]
    spec["obstacles_world"] = [S.obstacle_to_world(o, origin) for o in scen] if obstacles else []
    return spec


# ---- kinds --------------------------------------------------------------------------------------------------
def test_obstacle_kinds():
    assert classify("map polygon dark (fill 0.9)") == "building"
    assert classify("sign.aca_2m001 traffic_cone_01_aca", type_="circle", radius=0.17) == "cone"
    assert classify("curve.0i02s wired_metal_fence_curve", half_length=2, half_width=0.25) == "fence"
    assert classify("curve.0i004 water_canal_curve", half_length=2, half_width=6) == "fence"
    assert classify("model.shr_1i000 iso_container_dirty_shr", half_length=8.1, half_width=1.2) == "trailer"
    assert classify("sign.540 az_phoenix_lamp_single") == "pole"
    assert classify("model.ok_41004 ok_garage_double", half_length=10, half_width=6) == "building"
    assert classify("sign.526 trashbin_04", type_="circle", radius=0.22) == "prop"
    # scenario dicts: explicit kind (aliases), label, then shape only
    assert kind_of({"type": "rect", "kind": "container40", "half_length": 6, "half_width": 1.2}) == "trailer"
    assert kind_of({"type": "rect", "center": [0, 0], "half_length": 2.0, "half_width": 0.25}) == "fence"
    assert kind_of({"type": "rect", "center": [0, 0], "half_length": 8.1, "half_width": 1.3}) == "trailer"
    assert kind_of({"type": "circle", "center": [0, 0], "radius": 0.17}) == "cone"


# ---- scorer and live map see the game obstacles -------------------------------------------------------------
def test_scorer_converts_world_obstacles():
    spec = synth_spec()
    a = scenario_obstacles(spec)
    b = S.obstacles_of(spec)
    assert len(a) == len(b) == 4
    for p, q in zip(a, b):
        assert p["center"] == pytest.approx(q["center"], abs=1e-6)
        if p["type"] == "rect":
            assert p["yaw"] == pytest.approx(q["yaw"], abs=1e-6)
    sc = Scorer(spec, Rig.build(spec, None), "world")
    assert len(sc.obstacles) == 4


def test_livemap_draws_target_slots_ghost_and_kinds(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    spec = synth_spec()
    spec["map_source"] = {"slot": {"index": 1, "kind": "unload_medium"},
                          "candidate_slots": [{"index": 0, "kind": "unload_easy", "center": [1490.0, -790.0],
                                               "parked_yaw": 0.3, "length": 18.0, "width": 3.7},
                                              {"index": 1, "kind": "unload_medium", "center": [1500.0, -800.0],
                                               "parked_yaw": 0.3}]}
    kinds = sorted(k for k, _ in LM.obstacle_patches(spec))
    assert kinds == ["building", "cone", "pole", "trailer"]
    others = LM.other_slots(spec)
    assert [i for i, _, _ in others] == [0]  # the chosen one is drawn as the target, not faintly
    trac, trl = LM.ghost_rects(spec)
    x, z = spec["start"]["tractor_rear_axle"]
    assert min(math.dist((x, z), p) for p in trac) < 3.0 and len(trl) == 4
    route = {"path": [[30.0, 30.0, 1], [32.0, 21.0, 1], [30.0, 15.0, -1]]}
    out = LM.render_png(spec, tmp_path / "map.png", route, truck=(40.0, 30.0, 0.0))
    assert out.exists() and out.stat().st_size > 10000


# ---- sweep library ------------------------------------------------------------------------------------------
def test_geometry_key_ignores_yard_obstacles_origin_start():
    a = synth_spec()
    b = synth_spec(obstacles=False, origin=(-300.0, 4000.0, -2.0))
    b["yard"]["polygon"] = [[-10, -25], [45, -25], [45, 25], [-10, 25]]
    b["start"]["tractor_rear_axle"] = [25.6, 16.8]
    ex = "planner"
    assert SW.geometry_key(a, ex) == SW.geometry_key(b, ex)
    assert SW.geometry_key(a, ex) != SW.geometry_key(synth_spec(width=4.5), ex)
    m = synth_spec()
    m["start"]["tractor_rear_axle"][0] *= -1  # rig on the other side of the box: another library
    assert SW.geometry_key(a, ex) != SW.geometry_key(m, ex)


def toy_library(spec, cells_fn):
    """Two candidates in the canonical box frame with hand-made sweeps (no simulation)."""
    poses = SW.candidates(SW.side_of(spec), SW.BuildConfig(step=100.0, yaws_deg=(0.0,), scales=(1.0,)))
    poses = torch.cat([poses, poses + torch.tensor([[6.0, 0.0, 0.0, 0.0]])])[:2]
    grid = SW.build_grid(poses, spec, 0.5)
    return SW.BoxLibrary(poses, torch.tensor([1.0, 1.0]), [cells_fn(grid, p) for p in poses], grid, {"key": "toy"})


def strip(grid, pose, half_u=1.5, z_lo=-2.0, z_hi=None):
    """Cells of a strip from the pose down to the box mouth (canonical frame)."""
    c = Grid.centres(grid, torch.arange(grid.nx * grid.nz))
    x, z = float(pose[0]), float(pose[1])
    m = ((c[:, 0] - x).abs() <= half_u) & (c[:, 1] >= z_lo) & (c[:, 1] <= (z_hi or z))
    return torch.nonzero(m).flatten().int()


def test_for_spec_frames_yard_and_clearance():
    spec = synth_spec(obstacles=False)
    # rotate the scenario frame of the box: the library is in the box frame, so poses must follow the box
    spec["box"] = {**spec["box"], "opening_center": [5.0, -3.0], "into_yaw": 0.4}
    spec["yard"]["polygon"] = [[-60, -60], [80, -60], [80, 80], [-60, 80]]
    lib = toy_library(spec, strip)
    sw = SW.for_spec(lib, spec)
    bf = SW.BoxFrame(spec["box"])
    u, d = float(lib.poses[0, 0]), -float(lib.poses[0, 1])
    assert sw.poses[0, :2].tolist() == pytest.approx(bf.to_world(u, d), abs=1e-4)
    assert float(sw.poses[0, 2]) == pytest.approx(math.remainder(float(lib.poses[0, 2]) + 0.4, 2 * math.pi), abs=1e-5)
    pts = sw.grid.centres(sw.cells[0].long())
    assert torch.isfinite(pts).all()
    # the spec start (= the base set-up pose in the box frame) is row 0
    spec2 = synth_spec(obstacles=False)
    lib2 = toy_library(spec2, strip)
    sw2 = SW.for_spec(lib2, spec2)
    assert sw2.meta["start_row"] == 0 and sw2.poses[0, :2].tolist() == pytest.approx([32.0, 21.0], abs=1e-4)
    # a yard that cuts the second strip: that candidate gets success 0
    spec3 = synth_spec(obstacles=False)
    spec3["yard"]["polygon"] = [[-25, -20], [36, -20], [36, 40], [-25, 40]]
    sw3 = SW.for_spec(toy_library(spec3, strip), spec3)
    assert sw3.success.tolist() == [1.0, 0.0] and sw3.meta["yard_rejected"] == 1
    # obstacles: one beside strip 0 only; the building behind the box end is in the slot lane (ignored)
    spec4 = synth_spec(obstacles=False)
    spec4["obstacles"] = [{"type": "circle", "center": [32.0 - 2.5, 10.0], "radius": 0.3},
                          {"type": "rect", "center": [0.0, -21.0], "yaw": 1.5708, "half_length": 10.0,
                           "half_width": 1.5}]
    lib4 = toy_library(spec4, lambda g, p: torch.cat([strip(g, p), strip(g, [0.0, 0.0], 1.0, -19.5, 0.0)]))
    sw4 = SW.for_spec(lib4, spec4)
    ok, clr = SW.clear_handoffs(sw4, S.load_scenario(spec4))
    assert ok.tolist() == [1] and float(clr[0]) < 0.5 < float(clr[1])


def test_library_builds_in_parallel_and_caches(tmp_path):
    spec = synth_spec(obstacles=False)
    cfg = SW.BuildConfig(step=100.0, yaws_deg=(0.0,), scales=(1.0, 1.3), rollouts=2, chunk=16)
    msgs = []
    expert = ROOT / "data/models/deploy/expert.ts"
    if not expert.exists():
        pytest.skip("no exported expert")
    lib = SW.library(spec, expert, cfg, root=tmp_path, workers=2, show=msgs.append)
    assert lib.poses.shape[0] == 2 and float(lib.success[0]) == 1.0 and lib.cells[0].numel() > 100
    assert any("built in" in m for m in msgs) and lib.meta["build_s"] >= 0
    msgs.clear()
    again = SW.library(synth_spec(origin=(0.0, 0.0, 1.0)), expert, cfg, root=tmp_path, show=msgs.append)
    assert any("cached" in m for m in msgs) and torch.equal(again.success, lib.success)


# ---- deploy.auto --------------------------------------------------------------------------------------------
@pytest.fixture
def fake_library(monkeypatch):
    """SW.library -> a toy library: the trained set-up pose (row 0, a strip into the box) and one 6 m beside it."""
    def lib(spec, expert, cfg=None, **kw):
        return toy_library(spec, lambda g, p: torch.cat([strip(g, p, 1.5, 0.0), strip(g, [0.0, 0.0], 1.0, -18.0, 0.0)]))
    monkeypatch.setattr(SW, "library", lib)


def run_auto(tmp_path, spec, *args):
    p = tmp_path / "in.yaml"
    p.write_text(yaml.safe_dump(spec))
    out = tmp_path / "out.yaml"
    lines = []
    code = A.main(["--scenario", str(p), "--out", str(out), "--no-map", "--plan-time", "20", *args],
                  show=lines.append)
    return code, lines, out


def test_auto_refuses_without_yard_confirmed(tmp_path, fake_library):
    code, lines, _ = run_auto(tmp_path, synth_spec(), "--at", "1520,-790,40", "--run", "expert")
    assert code == 2 and "refusing to move the truck" in lines[0]


def test_auto_refuses_slot_outside_the_expert(tmp_path, fake_library, monkeypatch):
    monkeypatch.setattr(A, "OUT", tmp_path)
    code, lines, _ = run_auto(tmp_path, synth_spec(width=7.5, depth=29.0), "--at", "1520,-790,40",
                              "--expert", str(ROOT / "data/models/deploy/expert.ts"))
    assert code == A.REFUSED
    assert any("REFUSED: slot outside the expert's range" in m and "box width" in m for m in lines)


def test_auto_plans_around_game_obstacles_and_writes_the_handoff(tmp_path, fake_library, monkeypatch):
    monkeypatch.setattr(A, "OUT", tmp_path)
    code, lines, out = run_auto(tmp_path, synth_spec(), "--at", "1520,-790,40", "--no-fit")
    text = "\n".join(lines)
    assert code == 0, text
    assert "obstacles: 4 (" in text and "trailer" in text and "building" in text
    assert "route: ok" in text
    spec = yaml.safe_load(out.read_text())
    assert spec["handoff"]["candidate"] == 0 and spec["handoff"]["is_spec_start"]  # its toy sweep is clear
    assert spec["obstacles_world"] and spec["start"]["tractor_rear_axle"] == [32.0, 21.0]
    assert (tmp_path / "out_plan.png").exists() and (tmp_path / "out.json").exists()


def test_auto_runs_the_expert_in_process(tmp_path, fake_library, monkeypatch):
    """--run expert with the runner's own in-process fake ATS (-- --sim): picks the set-up, docks, scores."""
    monkeypatch.setattr(A, "OUT", tmp_path)
    expert = ROOT / "data/models/deploy/expert.ts"
    if not expert.exists():
        pytest.skip("no exported expert")
    code, lines, _ = run_auto(tmp_path, synth_spec(), "--at", "1520,-790,40", "--expert", str(expert),
                                "--run", "expert", "--yard-confirmed", "--", "--sim", "--out", str(tmp_path / "runs"))
    text = "\n".join(str(m) for m in lines)
    assert code == 0, text
    assert "run: python -m deploy.expert" in text and "attempt 1: success" in text, text


ATS = os.environ.get("CDL_ATS_DIR")


@pytest.mark.skipif(not ATS or not (Path(ATS) / "base_map.scs").exists(),
                    reason="set CDL_ATS_DIR to the ATS install to run")
def test_auto_picks_up_the_factory_frenzy_slot_and_refuses_its_shape(tmp_path, monkeypatch):
    """Real game files: the academy parking marker (7.5 x 29 m, 151 obstacles) is outside the v1/v2 expert."""
    monkeypatch.setattr(A, "OUT", tmp_path)
    lines = []
    code = A.main(["--at", "1786.3,2332.8,180", "--lesson", "training_course", "--no-map", "--game-dir", ATS,
                   "--out", str(tmp_path / "ff.yaml"), "--expert", str(ROOT / "data/models/deploy/expert.ts")],
                  show=lines.append)
    text = "\n".join(lines)
    assert code == A.REFUSED and "academy_parking 7.5 x 29 m" in text and "box width" in text, text
    spec = yaml.safe_load((tmp_path / "ff.yaml").read_text())
    kinds = {o.get("kind") for o in spec["obstacles_world"]}
    assert {"cone", "fence"} <= kinds and (tmp_path / "ff.png").exists()


# ---- deploy.roam: refresh and selection logic (no game, no UI) ----------------------------------------------------


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def fake_query(calls):
    def q(x, z):
        calls.append((x, z))
        # three slots east of the query point: grey nearest, then amber, then green
        mk = [(0, "grey", 10.0), (1, "amber", 20.0), (2, "green", 30.0), (3, "green", 60.0)]
        slots = [R.SlotView(i, "spot", (x + d, z), [(x + d - 1, z - 9), (x + d + 1, z - 9), (x + d + 1, z + 9),
                                                     (x + d - 1, z + 9)], (3.7, 18.0), st) for i, st, d in mk]
        return R.QueryResult((x, z), 0.0, 0.01, "usa", slots, [])
    return q


def test_roamer_requeries_only_after_moving_and_waiting():
    calls, clock = [], Clock()
    ro = R.Roamer(fake_query(calls), move=25.0, min_interval=3.0, clock=clock)
    pose = {"x": 0.0, "z": 0.0, "yaw": 0.0}
    assert ro.update(pose) and (ro.wait() or True)
    assert calls == [(0.0, 0.0)] and len(ro.result.slots) == 4
    clock.t = 10.0
    assert not ro.update({**pose, "x": 20.0})          # moved 20 m < 25 m
    clock.t = 11.0
    pose2 = {**pose, "x": 30.0}
    assert ro.update(pose2)                             # moved 30 m and > 3 s
    ro.wait()
    clock.t = 12.0
    assert not ro.update({**pose, "x": 70.0})           # moved again, but only 1 s since the last query
    clock.t = 14.5
    assert ro.update({**pose, "x": 70.0})
    ro.wait()
    assert calls == [(0.0, 0.0), (30.0, 0.0), (70.0, 0.0)] and ro.queries == 3
    ro.force = True
    clock.t = 20.0
    assert ro.update({**pose, "x": 71.0})               # forced (r key, unlock) re-query despite no movement


def test_roamer_never_blocks_on_a_slow_query():
    import threading
    gate = threading.Event()

    def slow(x, z):
        gate.wait(5)
        return fake_query([])(x, z)
    clock = Clock()
    ro = R.Roamer(slow, clock=clock)
    t0 = __import__("time").monotonic()
    assert ro.update({"x": 0.0, "z": 0.0, "yaw": 0.0})
    clock.t = 100.0
    assert not ro.update({"x": 500.0, "z": 0.0, "yaw": 0.0})  # one query at a time
    assert ro.busy and ro.result is None and __import__("time").monotonic() - t0 < 1.0
    gate.set()
    ro.wait()
    assert ro.result is not None and not ro.busy


def test_roamer_suggestion_selection_lock():
    calls, clock = [], Clock()
    ro = R.Roamer(fake_query(calls), clock=clock)
    pose = {"x": 0.0, "z": 0.0, "yaw": 0.0}
    ro.update(pose)
    ro.wait()
    assert ro.suggestion(pose).index == 2                    # nearest GREEN, not the nearest slot
    assert ro.selected(pose).index == 2
    assert ro.step(pose, 1) == 3 and ro.step(pose, 1) == 0   # n cycles by distance and wraps
    assert ro.step(pose, -1) == 3
    ro.select(1)
    s = ro.do_lock(pose)
    assert s.index == 1 and ro.locked == 1 and ro.locked_centre == (0.0, 0.0)
    clock.t = 50.0
    assert not ro.update({**pose, "x": 300.0})               # no re-query while locked
    assert ro.step(pose, 1) is None and ro.selected(pose).index == 1
    ro.unlock()
    assert ro.locked is None and ro.force
    # a truck facing +x (yaw -pi/2): slot 2 is 30 m straight ahead; facing -z (yaw 0) it is 90 deg right
    d, b = R.distance_bearing({"x": 0.0, "z": 0.0, "yaw": -math.pi / 2}, (30.0, 0.0))
    assert d == pytest.approx(30.0) and abs(b) < 1e-6 and R.bearing_text(b) == "ahead"
    assert R.distance_bearing({"x": 0.0, "z": 0.0, "yaw": 0.0}, (30.0, 0.0))[1] == pytest.approx(90.0)


def test_roam_app_auto_locks_and_renders(tmp_path, monkeypatch):
    """App with a fake pose source and query: --target nearest locks the suggestion (Target is stubbed: no
    subprocess), frames render headless, unlock returns to roaming."""
    import matplotlib
    matplotlib.use("Agg")
    locked = []

    class FakeTarget:
        def __init__(self, slot, centre, a, extra, on_exit=None):
            locked.append((slot.index, centre, a.run, extra))
            self.slot, self.lines, self.spec, self.plan, self.code = slot, ["route: ok"], None, None, None
            self.running = True

        def stop(self):
            self.running = False
    monkeypatch.setattr(R, "Target", FakeTarget)

    from types import SimpleNamespace
    pose_src = SimpleNamespace(pose={"x": 0.0, "z": 0.0, "yaw": 0.0, "hitch": 0.1})
    a = R.build_parser().parse_args(["--target", "nearest", "--expert", str(ROOT / "data/models/deploy/expert.ts")])
    app = R.App(a, ["--sim"], query=fake_query([]), pose_source=pose_src)
    app.tick()
    app.roamer.wait()
    app.tick()
    assert locked == [(2, (0.0, 0.0), None, ["--sim"])] and app.roamer.locked == 2
    out = app.frame(tmp_path / "f.png")
    assert out.stat().st_size > 5000
    app.command("escape")
    assert app.roamer.locked is None and app.target is None
    app.command("n")
    assert app.roamer.cursor is not None


# ---- drivable region (roads + lots) and the two-stage road route -------------------------------------------------
def test_drivable_region_joins_lot_and_road():
    from types import SimpleNamespace

    from ats_map import sectors as SEC
    from ats_map.drivable import DrivableMap, Region
    from ats_map.extract import Area
    nodes = {1: SimpleNamespace(x=60.0, z=0.0, yaw=math.pi / 2), 2: SimpleNamespace(x=-100.0, z=0.0, yaw=math.pi / 2),
             3: SimpleNamespace(x=0.0, z=200.0, yaw=0.0), 4: SimpleNamespace(x=0.0, z=150.0, yaw=0.0)}
    items = [SimpleNamespace(type=SEC.ROAD, data={"look": "x", "start": 1, "end": 2, "length": 160.0}),
             SimpleNamespace(type=SEC.ROAD, data={"look": "x", "start": 3, "end": 4, "length": 50.0})]
    md = SimpleNamespace(items=items, nodes=nodes)
    defs = SimpleNamespace(_load=lambda kind: {})
    lot = Area("light", [(40.0, -10.0), (100.0, -10.0), (100.0, 50.0), (40.0, 50.0)], "prefab test")
    slot = [(70.0, 20.0), (73.7, 20.0), (73.7, 38.0), (70.0, 38.0)]
    dm = DrivableMap(md, defs, [lot], 0.0, 0.0, 120.0, must=[slot])
    reg = dm.region([(72.0, 30.0), (-80.0, 0.0), (0.0, 180.0)])
    assert isinstance(reg, Region) and len(reg.polygon) >= 4
    assert reg.contains(72.0, 30.0) and reg.contains(-80.0, 0.0)    # the lot and the road leading to it
    assert not reg.contains(-80.0, 30.0)                            # off the 9 m road
    assert not reg.contains(0.0, 180.0) and len(reg.notes) == 1     # a road not connected to the lot
    assert 60 * 60 < reg.area_m2 < 60 * 60 + 170 * 12
    assert dm.region([(72.0, 30.0)]).polygon == reg.polygon          # cached per component


def test_two_stage_route_from_the_road():
    import torch as T

    from deploy.road_route import plan_two_stage
    from lofisim.route import PDIR
    spec = yaml.safe_load(BASE.read_text())
    spec["yard"]["polygon"] = [[-25, -20], [50, -20], [50, 24], [210, 24], [210, 10], [250, 10], [250, 50],
                               [210, 50], [210, 36], [50, 36], [50, 40], [-25, 40]]
    params, sc = SW.nominal_params(spec)
    goal = T.tensor([32.0, 21.0, -math.pi / 2, 0.0])
    path, info = plan_two_stage(sc, params, T.tensor([160.0, 30.0, math.pi / 2, 0.0]), goal)
    assert info["status"] == "ok" and info["stages"][-1]["stage"] == "into the lot" and info["verify"]["status"] == "ok"
    assert math.dist(path[-1, :2].tolist(), goal[:2].tolist()) < 1.5 and info["plan_s"] < 60
    assert bool(S.in_polygon(path[:, :2], sc.polygon).all())
    # facing away from the lot: forward to the turning square, turn, back along the road
    path2, info2 = plan_two_stage(sc, params, T.tensor([160.0, 30.0, -math.pi / 2, 0.0]), goal)
    assert info2["status"] == "ok" and info2["stages"][0]["stage"] == "forward to a turning place"
    assert float(path2[:, 0].max()) > 200.0 and int(path2[0, PDIR]) == 1
    # near starts are left to the plain planner
    assert plan_two_stage(sc, params, T.tensor([20.0, 30.0, 0.0, 0.0]), goal)[1]["status"] == "near"


def test_road_widths_and_medians():
    from types import SimpleNamespace

    from ats_map import sectors as SEC
    from ats_map.drivable import DrivableMap, RoadWidths
    units = {"road.a": {"name": "us 1-1 country 1"}, "road.b": {"name": "us 2-1-2 country 1"},
             "road.c": {"name": "XX hw 2 lanes", "road_size_left": "6", "road_size_right": "6", "road_offset": "5.5"}}
    defs = SimpleNamespace(_load=lambda kind: units)
    rw = RoadWidths(defs)
    assert rw.info("a") == (10.0, 0.0) and rw.info("b") == (22.0, 0.0) and rw.info("c") == (17.5, 5.5)
    nodes = {1: SimpleNamespace(x=50.0, z=0.0, yaw=math.pi / 2), 2: SimpleNamespace(x=-50.0, z=0.0, yaw=math.pi / 2)}
    md = SimpleNamespace(items=[SimpleNamespace(type=SEC.ROAD, data={"look": "c", "start": 1, "end": 2,
                                                                     "length": 100.0})], nodes=nodes)
    dm = DrivableMap(md, defs, [], 0.0, 0.0, 60.0)
    assert dm.medians and all(m["kind"] == "fence" and abs(m["half_width"] - 2.45) < 1e-6 for m in dm.medians)
    reg = dm.region([(0.0, 6.0)])
    assert reg.contains(0.0, 6.0) and reg.contains(0.0, -6.0) and reg.contains(0.0, 0.0)  # median painted ...
    assert kind_of(dm.medians[0]) == "fence"                                               # ... but an obstacle


def test_route_check_repairs_a_blocked_corridor():
    """verify_and_repair: a straight forward route through a parked trailer is simulated (tractor + trailer swept
    footprint), found blocked, and replanned locally around it."""
    import torch as T

    from deploy.road_route import check, rows_of, verify_and_repair
    from lofisim.route import RouteConfig
    spec = yaml.safe_load(BASE.read_text())
    spec["yard"]["polygon"] = [[-25, -20], [200, -20], [200, 40], [-25, 40]]
    spec["obstacles"] = [{"type": "rect", "center": [110.0, 21.0], "yaw": 0.0, "half_length": 3.0, "half_width": 3.0}]
    params, sc = SW.nominal_params(spec)
    import numpy as np
    Q = np.stack([np.arange(180.0, 39.9, -0.25), np.full(561, 21.0)], -1)  # west along z = 21, through the box
    path = rows_of(Q, float(params.L1[0]))
    state0 = T.tensor([180.0, 21.0, math.pi / 2, 0.0, 0.0, 0.0])
    k, _, _, why = check(sc, params, path, state0)
    assert k is not None and why == "footprint"
    goal = T.tensor([40.0, 21.0, math.pi / 2, 0.0])
    fixed, info = verify_and_repair(sc, params, path, state0, goal, RouteConfig(time_cap=20.0))
    assert fixed is not None and info["status"] == "ok" and len(info["repairs"]) >= 1, info
    assert check(sc, params, fixed, state0)[0] is None


def test_route_time_limit_scales_with_length():
    from deploy.route_drive import RouteDriveConfig, time_limit
    cfg = RouteDriveConfig()
    assert time_limit(cfg, 40.0) == pytest.approx(2 * 40 / 0.8 + 120)
    assert time_limit(cfg, 785.0) > 2000 > time_limit(cfg, 370.0) > 900   # the old fixed cap would have stopped it
    assert time_limit(RouteDriveConfig(timeout=600.0), 785.0) == 600.0


def test_soft_course_markers_are_scored_not_planned():
    from ats_map.kinds import is_soft
    spec = synth_spec()  # has a cone (label traffic_cone) among hard obstacles
    cones = [o for o in spec["obstacles_world"] if is_soft(o)]
    assert len(cones) == 1
    spec["soft_obstacles_world"] = cones
    spec["obstacles_world"] = [o for o in spec["obstacles_world"] if not is_soft(o)]
    assert len(S.obstacles_of(spec)) == 3                     # lofisim (planner, env, sweeps) ignores the cone
    assert len(scenario_obstacles(spec)) == 4                 # the scorer and the live map still see it
    assert classify("curve.tx_1t006 tx_sidewalk_1", half_length=2, half_width=1) == "kerb" and \
        is_soft({"type": "rect", "kind": "kerb", "center": [0, 0], "half_length": 1, "half_width": 1})


def test_pull_forward_path_stops_before_the_yard_edge():
    import torch as T

    from deploy.route_drive import pull_forward_path
    spec = yaml.safe_load(BASE.read_text())
    params, sc = SW.nominal_params(spec)
    # rig parked in the box (tractor rear axle near the opening, facing out of the box = +z): pull out towards z+
    st = T.tensor([[0.0, -5.0, math.pi, 0.0, 0.0, 0.0]])
    path = pull_forward_path(sc, params, st, max_m=60.0)
    assert path is not None and 5.0 <= float(path[-1, 6]) < 60.0
    assert float(path[-1, 1]) < 40.0                          # stops before the yard edge at z = 40
    assert pull_forward_path(sc, params, T.tensor([[0.0, 36.0, math.pi, 0.0, 0.0, 0.0]])) is None
