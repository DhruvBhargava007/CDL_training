"""Static obstacles: schema and frames, geometry, env encroachment, route planner, handoff sweeps, capture tool."""
import copy
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from lofisim import DockEnv
from lofisim import kinematics as K
from lofisim import route as R
from lofisim import scenario as S

ROOT = Path(__file__).resolve().parents[1]
SCN = ROOT / "scenarios/alley_dock_v1_vnl56.yaml"
BASE = yaml.safe_load(SCN.read_text())
TRAILER = {"type": "rect", "center": [20.0, 10.0], "yaw": 0.3, "half_length": 8.1, "half_width": 1.3}
POLE = {"type": "circle", "center": [-10.0, 25.0], "radius": 0.3}


def spec(obstacles=None, **kw):
    s = copy.deepcopy(BASE)
    if obstacles is not None:
        s["obstacles"] = obstacles
    s.update(kw)
    return s


def nominal(sc, n=1):
    return K.ParamRanges.nominal(sc.spec["rig"]).sample(n, "cpu")


# ---- schema and frames
def test_load_and_identity_without_obstacles():
    a, b = S.load_scenario(SCN), S.load_scenario(spec([TRAILER, POLE]))
    assert not a.has_obstacles and a.obstacle_rects.shape == (0, 5) and a.obstacle_circles.shape == (0, 3)
    assert b.has_obstacles and b.obstacle_rects.shape == (1, 5) and b.obstacle_circles.shape == (1, 3)
    g = torch.Generator().manual_seed(1)
    st = torch.rand(500, 6, generator=g) * torch.tensor([75., 60, 6.28, 1, 0, 0]) - torch.tensor([25., 20, 3.14, .5, 0, 0])
    rects = a.rects(st, nominal(a, 500))
    assert torch.equal(S.clearance(a, rects), S.cone_clearance(a, rects))  # unchanged without obstacles
    assert torch.equal(S.obstacle_clearance(a, rects), torch.full((500,), float("inf")))
    cb = S.clearance(b, rects)
    assert bool((cb <= S.cone_clearance(b, rects)).all()) and bool((cb < 0).any())
    with pytest.raises(ValueError):
        S.load_scenario(spec([{"type": "blob", "center": [0, 0]}]))
    with pytest.raises(ValueError):
        S.load_scenario(spec([{**TRAILER, "half_width": 0}]))


def test_world_frame_round_trip_and_union():
    origin = (1749.97, 2343.26, 0.925)
    w = S.obstacle_to_world(S.check_obstacle(TRAILER), origin)
    back = S.obstacle_from_world(w, origin)
    assert back["center"] == pytest.approx(TRAILER["center"]) and back["yaw"] == pytest.approx(TRAILER["yaw"])
    s = spec([POLE], world_origin={"x": origin[0], "z": origin[1], "yaw": origin[2]}, obstacles_world=[w])
    obs = S.obstacles_of(s)
    assert [o["type"] for o in obs] == ["circle", "rect"] and obs[1]["center"] == pytest.approx(TRAILER["center"])
    sc = S.load_scenario(s)
    assert sc.obstacle_rects[0].tolist() == pytest.approx([20.0, 10.0, 0.3, 8.1, 1.3], abs=1e-4)
    # world copy matches the scorer's frame convention (ats_bridge.geometry.local_to_world)
    from ats_bridge.geometry import local_to_world
    assert w["center"] == pytest.approx(list(local_to_world(*origin, *TRAILER["center"])))
    with pytest.raises(ValueError):
        S.obstacles_of(spec(obstacles_world=[w]))  # no world_origin
    from deploy import virtual
    assert virtual.obstacles_world(s)[1]["center"] == pytest.approx(w["center"])
    assert len(virtual.obstacles_scenario(s)) == 2
    added = virtual.add_obstacles(s, [TRAILER], world=False)
    assert len(added["obstacles"]) == 2 and s["obstacles"] == [POLE]


def test_rect_rect_clearance_matches_brute_force():
    g = torch.Generator().manual_seed(0)
    scale, off = torch.tensor([10., 10, 6.3, 3, 2]), torch.tensor([0., 0, -3.15, .2, .2])
    a = torch.rand(60, 5, generator=g, dtype=torch.float64) * scale + off
    b = torch.rand(5, 5, generator=g, dtype=torch.float64) * scale + off
    c = S.rect_rect_clearance(a, b)
    t = torch.linspace(0, 1, 300, dtype=torch.float64)[:, None]

    def edge_pts(r):
        cs = S.corners(r)
        return (cs[:, :, None] * (1 - t) + cs.roll(-1, 1)[:, :, None] * t).reshape(r.shape[0], -1, 2)
    pa, pb = edge_pts(a), edge_pts(b)
    brute = torch.minimum(torch.stack([S.point_rect_distance(pa[i], b).amin(-1) for i in range(60)]),
                          torch.stack([S.point_rect_distance(pb[j], a).amin(-1) for j in range(5)]).T)
    apart = c > 0
    assert torch.allclose(c[apart], brute[apart], atol=1e-6)
    assert bool((brute[~apart] < 0.05).all()) and 10 < int(apart.sum()) < 290
    # per-env obstacles give the same answer as one shared list
    per = S.rect_rect_clearance(a[:, None].expand(60, 2, 5), b[None].expand(60, 5, 5))
    assert torch.allclose(per[:, 0], c)


# ---- env
def test_env_counts_obstacle_contact_and_keeps_obs():
    sc0 = S.load_scenario(SCN)
    p = nominal(sc0)
    st0 = sc0.spec["start"]
    front = torch.tensor(st0["tractor_rear_axle"]) + 9.0 * K.fwd(torch.tensor(st0["tractor_yaw"]))
    wall = {"type": "rect", "center": front.tolist(), "yaw": 0.0, "half_length": 2.0, "half_width": 0.5}
    e0 = DockEnv(1, scenario=SCN, speed_mode="action", auto_reset=False)
    e1 = DockEnv(1, scenario=spec([wall]), speed_mode="action", auto_reset=False)
    o0, o1 = e0.reset(), e1.reset()
    assert torch.equal(o0, o1)  # the observation's clearance column ignores obstacles
    for _ in range(80):  # drive forward into the wall
        _, _, _, _, i0 = e0.step(torch.tensor([[0.0, 1.0]]))
        _, _, _, _, i1 = e1.step(torch.tensor([[0.0, 1.0]]))
    assert int(i0["encroachments"][0]) == 0 and int(i1["encroachments"][0]) == 1
    assert float(i1["clearance"][0]) < 0 and float(i0["clearance"][0]) > 1
    del p
    # batched per-env layouts == one layout per env
    e2 = DockEnv(2, scenario=SCN, speed_mode="action", auto_reset=False)
    e2.sc.set_batched_obstacles([[], [wall, POLE]])
    e2.reset()
    for _ in range(80):
        _, _, _, _, i2 = e2.step(torch.tensor([[0.0, 1.0], [0.0, 1.0]]))
    assert i2["encroachments"].tolist() == [0, 1]


# ---- route planner
def test_planner_avoids_obstacles_and_fails_fast():
    sc = S.load_scenario(SCN)
    p = nominal(sc)
    start = torch.tensor([5.0, 30.0, -math.pi / 2, 0.0])  # west of the handoff, facing it
    free = R.Planner(sc, p).plan(start)
    assert free is not None
    # a container across the straight line to the handoff
    sc.set_obstacles([{"type": "rect", "center": [18.0, 30.0], "yaw": 0.0, "half_length": 4.0, "half_width": 1.3}])
    pl = R.Planner(sc, p, R.RouteConfig(time_cap=30.0))
    path = pl.plan(start)
    assert path is not None and pl.last_status == "ok"
    assert not bool(R.blocked(sc, path[:, :4], p, 0.0).any())
    assert float(S.obstacle_clearance(sc, sc.rects(torch.cat([path[:, :4], torch.zeros(len(path), 2)], 1),
                                                   R._expand(p, len(path)))).min()) > 0.3
    # handoff pose itself blocked: rejected before any search
    g = R.handoff_pose(sc.spec)
    sc.set_obstacles([{"type": "circle", "center": g[:2].tolist(), "radius": 0.5}])
    pl = R.Planner(sc, p)
    assert pl.plan(start) is None and pl.last_status == "goal_blocked" and pl.last_time < 0.5
    # approach blocked ~1 m behind the handoff (the trailer rear is 13.85 m behind the tractor axle)
    back = g[:2] - 16.0 * K.fwd(g[2])
    sc.set_obstacles([{"type": "circle", "center": back.tolist(), "radius": 1.0}])
    pl = R.Planner(sc, p)
    assert pl.approach_free() < 2.5 and pl.plan(start) is None and pl.last_status == "approach_blocked"
    # start walled off by a ring of containers: disconnected (point relaxation), immediate
    ring = [{"type": "rect", "center": [5.0 + 9 * math.cos(a), 30.0 + 9 * math.sin(a)], "yaw": -a,
             "half_length": 3.2, "half_width": 0.5} for a in np.linspace(0, 2 * math.pi, 10, endpoint=False)]
    sc.set_obstacles(ring)
    pl = R.Planner(sc, p, R.RouteConfig(time_cap=5.0))
    assert pl.plan(start) is None and pl.last_status in ("disconnected", "start_blocked")
    # time cap
    sc.set_obstacles([])
    pl = R.Planner(sc, p, R.RouteConfig(time_cap=0.01, grid_heuristic=False))
    hard = torch.tensor([-5.0, 30.0, math.pi / 2, 0.0])  # facing away
    assert pl.plan(hard) is None and pl.last_status == "timeout" and pl.last_time < 1.0


def test_plan_docking_picks_a_clear_handoff():
    sc = S.load_scenario(SCN)
    p = nominal(sc)
    grid = R.Grid.around(sc.polygon)
    g0 = R.handoff_pose(sc.spec)
    g1 = g0.clone()
    g1[1] += 6.0
    # synthetic sweeps: candidate 0 sweeps a strip at z 18..24, candidate 1 at z 24..30
    def strip(z0, z1):
        pts = torch.stack(torch.meshgrid(torch.arange(5., 45, .2), torch.arange(z0, z1, .2), indexing="xy"),
                          -1).reshape(-1, 2)
        return torch.unique(grid.index(pts)).int()
    sw = R.Sweeps(torch.stack([g0, g1]), torch.tensor([1.0, 1.0]), [strip(18, 24), strip(24, 30)], grid,
                  {"layout_key": R.layout_key(sc.spec)})
    start = torch.tensor([10.0, 30.0, -math.pi / 2, 0.0])
    plain = R.plan_docking(sc, p, start, sw)
    assert plain.status == "ok" and plain.candidate == 0  # no obstacles: row 0 (the trained start) still filtered
    assert R.plan_docking(sc, p, start).candidate == -1  # without a library: the spec start, as Planner.plan
    weak = R.Sweeps(sw.poses, torch.tensor([0.0, 1.0]), sw.cells, grid, {})  # e.g. row 0's sweep leaves the yard
    assert R.plan_docking(sc, p, start, weak, R.RouteConfig(time_cap=30.0)).candidate == 1
    pref = R.plan_docking(sc, p, start, R.Sweeps(sw.poses, torch.tensor([0.5, 1.0]), sw.cells, grid, {}),
                          R.RouteConfig(time_cap=30.0), min_success=0.4, prefer=g1[:3])
    assert pref.candidate == 0 and pref.tried[0][0] == 0  # row 0 first, then the preferred ones
    sc.set_obstacles([{"type": "circle", "center": [40.0, 15.0], "radius": 0.3}])
    assert torch.isinf(R.Sweeps.clearance(R.Sweeps(sw.poses, sw.success, [torch.zeros(0).int()] * 2, grid, {}), sc)).all()
    pick = R.plan_docking(sc, p, start, sw, R.RouteConfig(time_cap=30.0))
    assert pick.status == "ok" and pick.candidate == 0  # trained start first when its sweep is clear
    sc.set_obstacles([{"type": "circle", "center": [40.0, 21.0], "radius": 0.3}])  # in candidate 0's sweep
    pick = R.plan_docking(sc, p, start, sw, R.RouteConfig(time_cap=30.0))
    assert pick.status == "ok" and pick.candidate == 1 and torch.allclose(pick.goal, g1)
    assert pick.sweep_clearance > 0.5 and pick.path is not None
    sc.set_obstacles([{"type": "rect", "center": [25.0, 24.0], "yaw": math.pi / 2, "half_length": 20,
                       "half_width": 4}])
    assert R.plan_docking(sc, p, start, sw).status == "no_clear_handoff"
    path = Path(__file__).parent / "_sweeps_tmp.pt"
    try:
        sw.save(path)
        assert len(R.Sweeps.load(path, sc.spec).cells) == 2
        with pytest.raises(ValueError):
            R.Sweeps.load(path, spec(box={**BASE["box"], "width": 4.0}))
    finally:
        path.unlink(missing_ok=True)


def test_layout_sampler_respects_box():
    import random

    from rl.expert.anywhere import sample_layout
    sc = S.load_scenario(SCN)
    rng = random.Random(0)
    w, D = sc.box_width / 2, sc.box_depth
    box = torch.tensor([[*(sc.box_center + D / 2 * sc.into).tolist(), sc.into_yaw, D / 2, w]])
    n = 0
    for _ in range(40):
        lay = sample_layout(sc, rng, 6, 0.5)
        n += len(lay)
        assert len(lay) <= 6
        if lay:
            sc.set_obstacles(lay)
            assert float(S.obstacle_clearance(sc, box[None])[0]) > 0
    assert n > 60


# ---- capture tool (synthetic telemetry, no live connection)
RIG = {"L1": 5.633, "hitch_offset": 0.272, "L2": 11.065}
ORIGIN = {"x": 1700.0, "z": 2400.0, "yaw": 0.6}


def virtual_spec():
    return spec(world_origin=dict(ORIGIN), name="alley_dock_v1_vnl56_virtual_test")


def rows_for(points, ref, yaws):
    """One telemetry row (FakeATS) per world point, with the reference point `ref` exactly on it."""
    from ats_bridge.recorder import flatten
    from deploy.fake_ats import FakeATS
    s = virtual_spec()
    t, r = s["rig"]["tractor"], s["rig"]["trailer"]
    rows = []
    for (px, pz), yaw in zip(points, yaws):
        f = np.array([-math.sin(yaw), -math.cos(yaw)])
        right = np.array([math.cos(yaw), -math.sin(yaw)])
        if ref.startswith("front"):
            lat = {"front": 0.0, "front-left": -1, "front-right": 1}[ref] * t["width"] / 2
            axle = np.array([px, pz]) - (RIG["L1"] + t["front_overhang"]) * f - lat * right
        else:  # trailer rear corner, straight rig
            lat = {"rear-left": -1, "rear-right": 1, "rear-centre": 0}[ref] * r["width"] / 2
            back = RIG["hitch_offset"] - RIG["L2"] - r["rear_overhang"]
            axle = np.array([px, pz]) - back * f - lat * right
        w = FakeATS(x=float(axle[0]), z=float(axle[1]), yaw=yaw, **RIG)
        got = []
        orig = w.tel.feed
        w.tel.feed = lambda m, got=got, orig=orig: (got.append(m), orig(m))
        w.frame()
        rows.append(flatten(got[-1]))
    configs = {m["id"]: m["attrs"] for m in FakeATS.configs(RIG["L1"], RIG["hitch_offset"], RIG["L2"])}
    return rows, configs


def rect_corners(c, yaw, L, W):
    f = np.array([-math.sin(yaw), -math.cos(yaw)])
    lf = np.array([-math.cos(yaw), math.sin(yaw)])
    return [np.asarray(c) + a * L / 2 * f + b * W / 2 * lf for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))]


def test_reference_points_and_fits():
    from deploy import obstacles as O
    s = virtual_spec()
    pts = rect_corners([1720.0, 2390.0], 0.4, 16.2, 2.6)
    for ref in ("front", "front-left", "front-right", "rear-left", "rear-right", "rear-centre"):
        rows, configs = rows_for(pts, ref, [0.3, 1.9, -2.5, 3.0])
        for row, p in zip(rows, pts):
            m = O.reference_point(row, configs, s, ref)
            assert (m.x, m.z) == pytest.approx(tuple(p), abs=1e-3), ref  # float32 world coords
    for order in ([0, 1, 2, 3], [2, 0, 3, 1], [0, 1, 2], [3, 1, 0]):
        g = np.random.default_rng(len(order))
        q = [pts[k] + g.normal(0, 0.03, 2) for k in order]
        o, res = O.fit_rect(q)
        assert o["center"] == pytest.approx([1720.0, 2390.0], abs=0.08) and res < 0.1
        assert 2 * o["half_length"] == pytest.approx(16.2, abs=0.1) and 2 * o["half_width"] == pytest.approx(2.6, abs=0.1)
        assert abs(S._wrap(2 * (o["yaw"] - 0.4))) < 0.02  # axis (yaw mod pi)
    padded, _ = O.fit_rect(pts, pad=0.2)
    assert padded["half_width"] == pytest.approx(1.5, abs=1e-6)
    ang = np.linspace(0, 2, 5)
    circ = [np.array([1710.0, 2410.0]) + 0.35 * np.array([math.cos(a), math.sin(a)]) for a in ang]
    o, res = O.fit_circle(circ)
    assert o["center"] == pytest.approx([1710.0, 2410.0], abs=1e-6) and o["radius"] == pytest.approx(0.35)
    assert O.fit_circle([circ[0]], pole_radius=0.25)[0]["radius"] == 0.25
    with pytest.raises(O.ObstacleError):
        O.fit_rect(pts[:2])
    with pytest.raises(O.ObstacleError):
        O.fit_circle(circ[:2])
    assert O.parse_rect("1,2,90,16,2.6")["yaw"] == pytest.approx(math.pi / 2)


class FakeLive:
    def __init__(self, rows, configs):
        self.rows_, self.configs, self.k, self.rows, self.hello = rows, configs, 0, [], {}

    def snapshot(self):
        return self.rows_[self.k], self.configs, self.rows_[0]


def quiet(*_, **__):
    pass


def test_interactive_capture_writes_world_obstacles(tmp_path):
    from deploy import obstacles as O
    s = virtual_spec()
    origin = (ORIGIN["x"], ORIGIN["z"], ORIGIN["yaw"])
    # a parked trailer and a pole, given in the scenario frame, marked in the world
    want = S.obstacle_to_world(S.check_obstacle(TRAILER), origin)
    pts = rect_corners(want["center"], want["yaw"], 16.2, 2.6)
    pole_w = S.obstacle_to_world(S.check_obstacle(POLE), origin)
    rows, configs = rows_for(pts + [pole_w["center"]], "front", [0.2, 1.0, 2.0, -1.0, 0.5])
    live = FakeLive(rows, configs)
    script = iter([("", 0), ("", 1), ("x", 1), ("", 2), ("u", 2), ("", 2), ("l", 2), ("r", 2), ("", 4), ("c", 4),
                   ("w", 4)])

    def ask(_):
        cmd, k = next(script)
        live.k = k
        return cmd
    path = O.capture(s, "test.yaml", tmp_path, "t", live, "front", pad=0.0, pole_radius=0.3, ask=ask, show=quiet)
    out = yaml.safe_load(Path(path).read_text())
    assert out["name"].endswith("_obst_t") and len(out["obstacles_world"]) == 2 and "obstacles" not in out
    sc = S.load_scenario(out)
    r = sc.obstacle_rects[0].tolist()
    assert r[:2] == pytest.approx(TRAILER["center"], abs=1e-3) and r[3:] == pytest.approx([8.1, 1.3], abs=1e-3)
    assert abs(S._wrap(2 * (r[2] - TRAILER["yaw"]))) < 1e-3
    assert sc.obstacle_circles[0].tolist() == pytest.approx([*POLE["center"], 0.3], abs=1e-3)
    assert len(out["obstacles_capture"]["obstacles"]) == 2
    # moving: not marked
    moving = FakeLive([dict(rows[0], **{"truck.speed": 1.0})], configs)
    msgs, steps = [], iter(["", "q"])
    assert O.capture(s, "t", tmp_path, "m", moving, ask=lambda _: next(steps), show=msgs.append) is None
    assert any("stop first" in m for m in msgs)
    with pytest.raises(O.ObstacleError):  # not anchored
        O.capture(spec(), "t", tmp_path, "n", live, ask=lambda _: "q", show=quiet)


def test_add_and_list_cli(tmp_path):
    from deploy import obstacles as O
    src = tmp_path / "v.yaml"
    src.write_text(yaml.safe_dump(virtual_spec()))
    msgs = []
    assert O.main(["add", "--scenario", str(src), "--rect", "20,10,17.2,16.2,2.6", "--circle=-10,25,0.3",
                   "--stamp", "a"], show=msgs.append) == 0
    out = tmp_path / "alley_dock_v1_vnl56_virtual_test_obst_a.yaml"
    sc = S.load_scenario(out)
    assert sc.obstacle_rects.shape == (1, 5) and sc.obstacle_circles.shape == (1, 3)
    assert float(sc.obstacle_rects[0, 2]) == pytest.approx(math.radians(17.2), abs=1e-4)
    assert O.main(["list", "--scenario", str(out)], show=msgs.append) == 0 and any("2 obstacles" in m for m in msgs)
    # an obstacle on the box is reported
    msgs = []
    assert O.main(["add", "--scenario", str(src), "--rect", "0,-9,0,4,2", "--stamp", "b"], show=msgs.append) == 0
    assert any("dock box" in m for m in msgs)
    assert O.main(["add", "--scenario", str(src), "--rect", "0,-9,0,4,2", "--stamp", "b"], show=quiet) == 2  # exists


def test_example_scenario_loads():
    ex = ROOT / "scenarios/alley_dock_v1_vnl56_obstacles.yaml"
    sc = S.load_scenario(ex)
    assert sc.has_obstacles
    base = yaml.safe_load(SCN.read_text())
    s = yaml.safe_load(ex.read_text())
    for k in ("rig", "yard", "box", "cones", "start", "checkpoints"):
        assert s[k] == base[k]
