"""lofisim.route: deadline / cancel, coarse-first, leaving starting contacts, final straight run, Tracker API."""
import math
from pathlib import Path

import pytest
import torch

from lofisim import kinematics as K
from lofisim import route as R
from lofisim import scenario as S

SCN = Path(__file__).resolve().parents[1] / "scenarios/alley_dock_v1_vnl56.yaml"


@pytest.fixture(scope="module")
def setup():
    sc = S.load_scenario(SCN)
    return sc, K.ParamRanges.nominal(sc.spec["rig"]).sample(1, "cpu")


def test_contacts_agree_with_blocked(setup):
    sc, p = setup
    sc = S.load_scenario(SCN)
    sc.set_obstacles([{"type": "rect", "center": [10.0, 10.0], "yaw": 0.4, "half_length": 6, "half_width": 1.2},
                      {"type": "circle", "center": [-5.0, 5.0], "radius": 1.0}])
    g = torch.Generator().manual_seed(0)
    pose = torch.rand(3000, 4, generator=g) * torch.tensor([80., 65, 6.3, 1.2]) - torch.tensor([28., 22, 3.15, .6])
    for m in (0.0, 0.4):
        c = R.contacts(sc, pose, p, m)
        assert c.shape == (3000, 1 + 8 + 3 + 1 + 1)
        assert torch.equal(c.any(-1), R.blocked(sc, pose, p, m))


def test_deadline_and_cancel(setup):
    sc, p = setup
    hard = torch.tensor([-5.0, 30.0, math.pi / 2, 0.0])
    pl = R.Planner(sc, p)
    assert pl.plan(hard, deadline_s=0.05) is None and pl.last_status == "timeout" and pl.last_time < 1.0
    calls = []
    pl = R.Planner(sc, p)
    assert pl.plan(hard, should_stop=lambda: calls.append(1) or len(calls) > 3) is None
    assert pl.last_status == "cancelled" and len(calls) == 4


def test_coarse_first_finds_the_east_wall_route(setup):
    """From (40, 32) facing east (near the east yard line) the fine grid alone runs out of nodes (~14 s)."""
    sc, p = setup
    start = torch.tensor([40.0, 32.0, -math.pi / 2, 0.0])
    pl = R.Planner(sc, p, R.RouteConfig(coarse_first=True, coarse_time=15.0, time_cap=30.0))
    path = pl.plan(start)
    assert path is not None and pl.last_status == "ok" and pl.last_nodes < 300000
    assert not bool(R.blocked(sc, path[:, :4], p, 0.0).any())


def test_start_in_the_box_can_leave(setup):
    """Straight rig parked in the box: cones 0.35 m from the trailer, inside the 0.4 m margin."""
    sc, p = setup
    st = sc.spec["start"]
    back = float(p.L2[0] + sc.spec["rig"]["trailer"]["rear_overhang"] - p.hitch_offset[0])
    start = torch.tensor([0.0, -(16.5 - back), math.pi, 0.0])  # trailer rear 16.5 m deep, tractor facing out
    assert bool(R.blocked(sc, start[None], p, 0.4)[0]) and not bool(R.blocked(sc, start[None], p, 0.0)[0])
    pl = R.Planner(sc, p, R.RouteConfig(time_cap=20.0))
    path = pl.plan(start)
    assert path is not None and pl.last_status == "ok" and pl.near is not None
    assert not bool(R.blocked(sc, path[:, :4], p, 0.0).any())  # never touches anything
    # away from the box the full margin applies again
    far = path[path[:, 1] > 18.0, :4]
    assert far.shape[0] > 10 and not bool(R.blocked(sc, far, p, 0.39).any())
    del st


def test_final_run_ends_straight(setup):
    sc, p = setup
    start = torch.tensor([5.0, 30.0, -math.pi / 2, 0.0])
    pl = R.Planner(sc, p, R.RouteConfig(final_run=6.0, time_cap=20.0))
    path = pl.plan(start)
    assert path is not None and pl.last_status == "ok"
    g = pl.goal
    tail = path[path[:, R.PS] > float(path[-1, R.PS]) - 6.0]
    assert bool((tail[:, R.PDIR] == 1).all()) and float(tail[:, R.PSTEER].abs().max()) < 0.05
    assert float(torch.hypot(path[-1, 0] - g[0], path[-1, 1] - g[1])) < 1.5
    assert abs(float(path[-1, R.PHITCH])) < 0.09
    assert bool((path[1:, R.PS] >= path[:-1, R.PS]).all())


def test_tracker_status_api(setup):
    sc, p = setup
    start = torch.tensor([5.0, 30.0, -math.pi / 2, 0.0])
    path = R.Planner(sc, p).plan(start)
    tr = R.Tracker([path, None], p)
    st = torch.zeros(2, 6)
    st[:, :4] = start
    out = tr.status(st)
    assert out["legs"][0] == len(R.legs(path)) and out["dir"][0] in (-1, 1) and out["dir"][1] == 0
    assert float(out["deviation"][0]) < 1e-3 and float(out["progress"][0]) == 0.0
    assert float(out["remaining"][0]) == pytest.approx(float(path[-1, R.PS]))
    assert 0 < float(out["remaining_leg"][0]) <= float(out["remaining"][0])
    assert bool(out["done"][1]) and float(out["remaining"][1]) == 0.0
    st[0, 1] += 1.5  # off the path sideways (the path heads east)
    tr.step(st, torch.zeros(2))
    assert float(tr.deviation(st)[0]) == pytest.approx(1.5, abs=0.3)


def test_final_run_auto_and_obstacle_margin(setup):
    sc, p = setup
    start = torch.tensor([5.0, 30.0, -math.pi / 2, 0.0])
    pl = R.Planner(sc, p, R.RouteConfig(time_cap=30.0))
    path = pl.plan(start, final_run="auto")
    assert path is not None and pl.final_ok is True and abs(float(path[-1, R.PHITCH])) < 0.09
    # auto falls back to no straight finish when the approach is too short for it
    g = R.handoff_pose(sc.spec)
    sc2 = S.load_scenario(SCN)
    sc2.set_obstacles([{"type": "circle", "center": (g[:2] - 20.0 * K.fwd(g[2])).tolist(), "radius": 1.0}])
    pl = R.Planner(sc2, p, R.RouteConfig(time_cap=30.0))
    pl.plan(start, final_run="auto")
    assert pl.last_status != "cancelled"
    # obstacle margin: a route past a container keeps obstacle_margin from it
    sc2.set_obstacles([{"type": "rect", "center": [18.0, 30.0], "yaw": 0.0, "half_length": 4.0, "half_width": 1.3}])
    pl = R.Planner(sc2, p, R.RouteConfig(time_cap=30.0, obstacle_margin=0.8))
    path = pl.plan(start)
    assert path is not None
    st = torch.cat([path[:, :4], torch.zeros(len(path), 2)], 1)
    assert float(S.obstacle_clearance(sc2, sc2.rects(st, R._expand(p, len(path)))).min()) > 0.75
    lim = R.speed_limits(sc2, path, p)
    assert lim.shape == (len(path),) and float(lim.min()) >= 0.349 and float(lim.max()) == 1.0


def test_slot_planner_docks_into_the_box(setup):
    sc, p = setup
    pl = R.SlotPlanner(sc, p, R.RouteConfig(max_nodes=60000))
    path = pl.plan(R.handoff_pose(sc.spec))
    assert path is not None and pl.last_status == "ok" and 0 < pl.closure_row < len(path) - 1
    assert bool((path[pl.closure_row + 1:, R.PDIR] == -1).all())
    err = sc.trailer_errors(torch.cat([path[-1:, :4], torch.zeros(1, 2)], 1), p)
    c3 = sc.spec["checkpoints"]["C3"]
    assert float(err["depth"]) >= c3["min_depth"] and abs(float(err["lateral"])) <= c3["max_lateral"]
    assert abs(float(err["theta"])) <= c3["max_heading"]
    assert not bool(R.contacts(sc, path[:, :4], p, 0.0).any())


def test_slot_infeasible_detects_a_blocked_box_mouth(setup):
    _, p = setup
    sc2 = S.load_scenario(SCN)
    assert R.slot_infeasible(sc2, p) is None
    sc2.set_obstacles([{"type": "rect", "center": [0.0, 9.0], "yaw": math.pi / 2, "half_length": 10.0,
                        "half_width": 1.3}])  # a trailer parked across the front of the box
    assert R.slot_infeasible(sc2, p) is not None
    d = R.plan_slot(sc2, p, torch.tensor([30.0, 25.0, -math.pi / 2, 0.0]))
    assert d.path is None and d.infeasible


def test_precomputed_heuristics(setup):
    sc, p = setup
    start = torch.tensor([5.0, 30.0, -math.pi / 2, 0.0])
    own = R.Planner(sc, p, R.RouteConfig(grid_heuristic=True))
    ctg = R.Planner(sc, p, R.RouteConfig(grid_heuristic=False), cost_to_go=(own.dist2d, own.grid_meta))
    assert torch.equal(ctg.dist2d, own.dist2d) and ctg.plan(start, deadline_s=30) is not None
    g = R.handoff_pose(sc.spec)
    guide = torch.stack([start[:2], g[:2] - 20 * K.fwd(g[2]), g[:2]])
    pl = R.Planner(sc, p, R.RouteConfig(grid_heuristic=False), guide=guide)
    assert pl.dist2d is None and pl.plan(start, deadline_s=30) is not None
    assert float(pl.heuristic(start[None])[0]) >= float(R.Planner(sc, p).heuristic(start[None])[0])


def test_reverse_finish(setup):
    """Routes that must end reversing: into an open-yard spot, and back to a half-docked (C2-like) pose from a pose
    lined up in front of the box. A forward finish cannot end with the trailer in the box at all."""
    sc, p = setup
    back = float(p.L2[0] + sc.spec["rig"]["trailer"]["rear_overhang"] - p.hitch_offset[0])
    c2 = torch.tensor([0.0, -(3.0 - back), math.pi, 0.0])  # straight, trailer rear 3 m deep, tractor facing out
    near = torch.tensor([0.0, 25.0, math.pi, 0.0])
    assert R.Planner(sc, p, R.RouteConfig(max_nodes=20000), goal=c2).plan(near) is None
    pl = R.Planner(sc, p, R.RouteConfig(finish_reverse=True, max_nodes=50000), goal=c2)
    path = pl.plan(near)
    assert path is not None and path[-1, R.PDIR] == -1
    assert float(torch.hypot(path[-1, 0] - c2[0], path[-1, 1] - c2[1])) < 1.0
    assert not bool(R.blocked(sc, path[:, :4], p, 0.0).any())
    spot = torch.tensor([30.0, 5.0, 0.0, 0.0])
    pl = R.Planner(sc, p, R.RouteConfig(finish_reverse=True, max_nodes=200000), goal=spot)
    path = pl.plan(torch.tensor([10.0, 30.0, math.pi / 2, 0.0]))
    assert path is not None and path[-1, R.PDIR] == -1
