"""Dock from anywhere in the deploy stack: route phase (lofisim.route via deploy.route_drive) -> handoff -> expert,
on the in-process fake ATS (--sim). Never talks to the game."""
import copy
import itertools
import json
import math
from pathlib import Path

import pyarrow.parquet as pq
import pytest
import torch
import yaml

from ats_bridge.scorer import load_scenario, score_file, score_rows
from deploy import coach, dock, expert
from deploy.coach import KeysDirection

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "scenarios/alley_dock_v1.yaml"
EXPERT_TS = ROOT / "data/models/deploy/expert.ts"
START_YAW = -math.pi / 2  # alley_dock_v1 start: (32, 21), facing east

# scenario-frame tractor poses (x, z, yaw, hitch)
POSES = {
    "turned_140deg": (25.0, 15.0, START_YAW + math.radians(140), 0.0),
    "corner_facing_wall": (40.0, 32.0, START_YAW, 0.0),  # NE corner, nose ~4 m from the east yard line
    "west_wall_reversed": (-12.0, 30.0, math.pi / 2, 0.2),  # far end, facing the west line, hitch folded a bit
}


def quiet(*_):
    pass


def outdir(tmp_path, name):
    (d,) = (tmp_path / "out").glob(f"{name}_*")
    return d


class Placed:
    """Wraps deploy.dock.setup: after the fake ATS is built, move the rig to a scenario-frame pose."""

    def __init__(self, pose):
        self.pose, self.real, self.seen = pose, dock.setup, {}

    def __call__(self, a, show=print):
        from deploy.virtual import to_world
        d, spec, w = self.real(a, show)
        o = spec["world_origin"]
        x, z = to_world((o["x"], o["z"], o["yaw"]), *self.pose[:2])
        w.state = torch.tensor([[x, z, self.pose[2] + o["yaw"], self.pose[3], 0.0, 0.0]])
        w.frame()
        self.seen.update(d=d, spec=spec, w=w)
        return d, spec, w


def run_from(module, pose, args, monkeypatch, **kw):
    placed = Placed(pose)
    monkeypatch.setattr(module, "setup", placed)
    return module.main(args, show=quiet, **kw), placed


def expert_args(tmp_path, *extra):
    ex = str(EXPERT_TS) if EXPERT_TS.exists() else "planner"
    return ["--scenario", str(BASE), "--sim", "--yard-confirmed", "--out", str(tmp_path / "out"), "--expert", ex,
            *extra]


@pytest.mark.parametrize("name", list(POSES))
def test_expert_docks_from_far_and_odd_poses(name, tmp_path, monkeypatch):
    pose = POSES[name]
    code, placed = run_from(expert, pose, expert_args(tmp_path), monkeypatch)
    assert code == 0
    out = outdir(tmp_path, "expert")
    r = json.loads((out / "attempt_001.json").read_text())
    assert r["outcome"] == "success", (name, r.get("abort"), r["route"])
    assert r["route_mode"] and [c["id"] for c in r["checkpoints"]] == ["C0", "C1", "C2", "C3"]
    c0, c1 = r["checkpoints"][0], r["checkpoints"][1]
    # C0 = where the attempt began (logged pose), C1 = the set-up pose reached at the handoff
    assert math.dist(c0["pose"][:2], pose[:2]) < 0.3
    assert c1["t"] == pytest.approx(r["setup_s"]) and r["setup_s"] > 10
    assert math.dist(c1["pose"][:2], (32.0, 21.0)) < 1.5
    assert r["route"]["plans"] and r["route"]["handoff_error"]["pos_m"] < 1.5
    assert r["rescues"] == 0 and abs(r["final"]["lateral_m"]) <= 0.25
    rows = pq.read_table(out / "attempt_001.parquet").to_pylist()
    route = [x for x in rows if x["phase"] == "route"]
    assert route and all(x["cmd.route"] == 1 for x in route)
    assert {x["cmd.route"] for x in rows if x["phase"] == "attempt"} == {0}
    assert max(abs(x["truck.speed"]) for x in route) < 1.2
    # route-phase direction changes are not pull-ups: all pull-ups counted happened while docking
    assert all(p["after"] != "C0" for p in r["penalties"] if p["reason"] == "pull_up")
    # offline rescoring of the log agrees (route mode comes from the cmd.route column)
    again = score_file(out / "attempt_001.parquet", load_scenario(BASE) | {"world_origin": placed.seen["spec"][
        "world_origin"]})
    assert again["outcome"] == "success" and again["route_mode"]
    assert again["setup_s"] == pytest.approx(r["setup_s"], abs=1e-6) and again["pull_ups"] == r["pull_ups"]


def test_expert_next_attempt_routes_out_of_the_box(tmp_path):
    """No drive-back between attempts: attempt 2 starts in the box and routes to the set-up first."""
    assert expert.main(expert_args(tmp_path, "--attempts", "2"), show=quiet) == 0
    s = json.loads((outdir(tmp_path, "expert") / "summary.json").read_text())
    a, b = s["results"]
    assert a["outcome"] == b["outcome"] == "success"
    assert a["setup_s"] == pytest.approx(0.0, abs=0.5)  # attempt 1 starts at the set-up pose: trivial route
    assert b["setup_s"] > 30 and b["checkpoints"][0]["pose"][1] < 0  # began in the box (z < 0 past the opening)
    assert "start_reset" not in b and b["repositions"] == []


def test_coach_with_sim_learner_from_turned_pose(tmp_path, monkeypatch):
    args = expert_args(tmp_path, "--human", "sim", "--theta", "0.6", "--lam", "0.7")
    code, _ = run_from(coach, POSES["turned_140deg"], args, monkeypatch)
    assert code == 0
    out = outdir(tmp_path, "coach")
    r = json.loads((out / "attempt_001.json").read_text())
    assert r["outcome"] in ("success", "timeout") and r["last_checkpoint"] in ("C1", "C2", "C3")
    assert r["route"]["handoff_t"] is not None
    rows = pq.read_table(out / "attempt_001.parquet").to_pylist()
    route = [x for x in rows if x["phase"] == "route" and x.get("cmd.lam_eff") is not None]
    assert route  # the learner was blended with the route tracker's steering during the route
    x = next(x for x in route[len(route) // 2:] if x["cmd.lam_eff"] == pytest.approx(0.7))
    assert x["cmd.steer"] == pytest.approx(0.7 * x["cmd.expert"] + 0.3 * x["cmd.human"], abs=0.25)


class RouteKeys(KeysDirection):
    """Scripted learner lever for --direction keys: drives against the route for a while, lets go (stop), then
    follows the route's direction (cmd.route_dir); after the handoff it holds reverse."""

    def __init__(self, driver_box, against_s=4.0):
        super().__init__(probe=lambda code: False)
        self.box, self.against_s, self.t0, self.against, self.docking = driver_box, against_s, None, None, False

    def reset(self):
        pass

    def want(self, st=None, auto=0):
        self.t0 = st.mono if self.t0 is None else self.t0
        t = st.mono - self.t0
        cmd = self.box["d"].cmd
        rd = cmd.get("cmd.route_dir")
        self.docking |= cmd.get("cmd.route") == 0
        if self.docking:
            return -1
        if t < 1.0:
            return 0
        if t < 1.0 + self.against_s:
            if self.against is None:
                self.against = -(rd or 1)
            return self.against
        if t < 1.0 + self.against_s + 4.0:
            return 0
        return int(rd or 0)


def test_coach_keys_against_route_replans_when_stopped(tmp_path, monkeypatch):
    spec = yaml.safe_load(BASE.read_text())
    spec["failure"]["time_limit_s"] = 15.0
    p = tmp_path / "spec.yaml"
    p.write_text(yaml.safe_dump(spec))
    placed = Placed(POSES["turned_140deg"])
    monkeypatch.setattr(coach, "setup", placed)
    src = RouteKeys(placed.seen)
    args = ["--scenario", str(p), "--sim", "--yard-confirmed", "--out", str(tmp_path / "out"), "--human", "sim",
            "--theta", "0.9", "--lam", "1.0", "--direction", "keys"]
    assert coach.main(args, show=quiet, direction=src) == 0
    r = json.loads((outdir(tmp_path, "coach") / "attempt_001.json").read_text())
    assert "learner drove against the route direction" in r["route"]["replans"]
    assert len(r["route"]["plans"]) >= 2 and r["route"]["handoff_t"] is not None
    assert r["outcome"] == "timeout" and r["last_checkpoint"] in ("C1", "C2")  # 15 s of reversing after set-up


def test_rescue_drives_route_back_to_setup(tmp_path, monkeypatch):
    """A hard-hitch rescue mid-dock: the route drive-back returns to the set-up pose, the attempt finishes."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from test_autopilot import planner_with_fault
    spec = yaml.safe_load(BASE.read_text())
    spec["rescue"]["hard_hitch"] = 0.85
    spec["failure"]["max_hitch"] = 0.8
    p = tmp_path / "spec.yaml"
    p.write_text(yaml.safe_dump(spec))
    load, _, state = planner_with_fault(stop_hitch=0.8)
    monkeypatch.setattr(expert, "load_expert", load)
    args = ["--scenario", str(p), "--sim", "--yard-confirmed", "--out", str(tmp_path / "out")]
    assert expert.main(args, show=quiet) == 0
    r = json.loads((outdir(tmp_path, "expert") / "attempt_001.json").read_text())
    assert state["folded"] and r["rescues"] == 1 and r["outcome"] == "success"
    (rp,) = r["repositions"]
    assert rp["status"] == "ok" and rp["plans"] and rp["error"]["pos_m"] <= 1.5
    rows = pq.read_table(outdir(tmp_path, "expert") / "attempt_001.parquet").to_pylist()
    back = [x for x in rows if x["phase"] == "reposition"]
    assert back and all(x["segment"] == 0 for x in back) and max(abs(x["truck.speed"]) for x in back) <= 1.05


def test_route_file_for_livemap(tmp_path):
    from ats_bridge.livemap import load_route, route_runs
    from deploy.route_drive import plan_route, publish
    from lofisim import kinematics as K
    from lofisim import scenario as S
    spec = load_scenario(BASE)
    spec["world_origin"] = {"x": 1.0, "z": 2.0, "yaw": 0.3}
    sc = S.load_scenario(spec)
    p = K.ParamRanges.nominal(spec["rig"])
    params = K.Params(**{k: torch.tensor([v[0]]) for k, v in vars(p).items()})
    path, info = plan_route(sc, params, torch.tensor(POSES["turned_140deg"]))
    assert path is not None and info["legs"] >= 1
    f = tmp_path / "route.json"
    publish(f, spec, path, torch.tensor([32.0, 21.0, START_YAW, 0.0]))
    m = load_route(f, spec)
    assert m["active"] and m["handoff"][:2] == [32.0, 21.0]
    runs = route_runs(m["path"])
    assert len(runs) == info["legs"] and {d for d, _, _ in runs} <= {-1, 1}
    assert math.dist((runs[-1][1][-1], runs[-1][2][-1]), (32.0, 21.0)) < 1.0
    other = copy.deepcopy(spec)
    other["world_origin"]["x"] = 5.0
    assert load_route(f, other) is None  # another anchoring (e.g. a --sim run) is not drawn
    publish(tmp_path / "nodir" / "x.json", {"name": "x"}, None, torch.zeros(4))  # never raises


def test_planning_never_starves_the_send_loop():
    """While a route is planned (seconds of CPU) the driver keeps sending input well inside the plugin's 200 ms
    watchdog (wall clock), with the brake held and motion 0, and the fake plugin stays armed."""
    import time

    from deploy.ats_driver import truck_state
    from deploy.dock import DockObs, driver_config
    from deploy.fake_ats import FakeATS
    from deploy.route_drive import RouteDriveConfig, plan_alive
    from deploy.virtual import anchor, geofence, to_world
    w = FakeATS()
    spec = anchor(load_scenario(BASE), truck_state(w.tel.row, w.tel.configs), w.tel.configs, "t")
    o = spec["world_origin"]
    pose = POSES["corner_facing_wall"]  # the slowest start: the fine search runs into its cap first
    x, z = to_world((o["x"], o["z"], o["yaw"]), *pose[:2])
    w.state = torch.tensor([[x, z, pose[2] + o["yaw"], pose[3], 0.0, 0.0]])
    w.frame()
    d = w.driver(driver_config(spec), show=quiet)
    d.anchor = geofence(spec)[0]
    d.arm()
    sent, real = [], w.inputs.live

    def live(*a, **kw):
        sent.append((time.monotonic(), kw.get("aforward"), kw.get("abackward")))
        return real(*a, **kw)
    w.inputs.live = live
    ctx = DockObs(spec, w.tel.configs)
    s = ctx.scenario_state(d.state())
    t0 = time.monotonic()
    path, info = plan_alive(d, ctx.env.sc, ctx.env.params, s[0, :4], None, 0.0, RouteDriveConfig(plan_timeout=3.0))
    # what matters here is the send loop while planning runs, not whether planning finishes inside its caps (that
    # depends on machine load); planning ran for at least one try either way
    assert path is not None or info["tries"], info
    assert time.monotonic() - t0 > 1.0 and len(sent) > 20
    gaps = [b[0] - a[0] for a, b in itertools.pairwise(sent)]
    # 60 Hz loop; the plugin releases everything after 200 ms of silence: that watchdog is the requirement (a
    # loaded machine can delay single ticks well past 1/60 s)
    assert max(gaps) < 0.19, max(gaps)
    assert all(f == 0.0 and b > 0 for _, f, b in sent)  # brake held, no throttle
    assert w.inputs.armed and abs(float(w.state[0, 4])) < 0.05
    d.close()


def test_plan_route_falls_back_for_a_start_in_the_box():
    from deploy.route_drive import plan_route
    from lofisim import kinematics as K
    from lofisim import scenario as S
    from lofisim.route import blocked
    spec = load_scenario(BASE)
    sc = S.load_scenario(spec)
    p = K.ParamRanges.nominal(spec["rig"])
    params = K.Params(**{k: torch.tensor([v[0]]) for k, v in vars(p).items()})
    path, info = plan_route(sc, params, torch.tensor([0.0, -2.2, math.pi, 0.0]))  # docked, centred
    # lofisim.route now lets the rig leave its starting contacts (cones within the margin), so the first try
    # (full margin) already succeeds; the smaller-margin fallbacks remain for other cases
    assert path is not None and info["tries"][0]["result"] == "ok"
    assert not bool(blocked(sc, path[:, :4], params, 0.0).any())


def test_inputs_view_route_modes():
    from deploy.inputs_view import interpret
    from deploy.share import KEYS
    assert "cmd.route" in KEYS
    assert interpret({"steer": 0.2, "route": 1})[0] == "AUTOPILOT · route to set-up"
    assert interpret({"steer": 0.2, "route": 1, "human": 0.1, "lam": 0.5})[0] == "COACHING · route to set-up"
    assert interpret({"steer": 0.2, "route": 0, "human": 0.1, "lam": 0.5})[0] == "COACHING"
    assert interpret({"steer": 0.2, "route": 0})[0] == "EXPERT DRIVING"
    assert interpret({"steer": 0.2, "reposition": 1, "route": 1})[0].startswith("AUTOPILOT · driving back")


def test_dockobs_expert_checkpoints_count_from_handoff():
    """After the handoff the expert sees its training checkpoints (C1 = trailer swing), not the scorer's."""
    from deploy.ats_driver import truck_state
    from deploy.fake_ats import FakeATS
    from deploy.virtual import anchor
    w = FakeATS()
    spec = anchor(load_scenario(BASE), truck_state(w.tel.row, w.tel.configs), w.tel.configs, "t")
    ctx = dock.DockObs(spec, w.tel.configs)

    class Sc:
        t, passed = 50.0, 1  # the scorer has C1 = set-up done
    st = truck_state(w.tel.row, w.tel.configs)
    ctx.route()
    ctx.update(st, Sc)
    assert int(ctx.env.next_cp[0]) == 1 and float(ctx.env.time[0]) == 0.0
    ctx.handoff(40.0)
    ctx.update(st, Sc)
    assert int(ctx.env.next_cp[0]) == 1 and float(ctx.env.time[0]) == pytest.approx(10.0)
    o = spec["world_origin"]
    from deploy.virtual import to_world
    x, z = to_world((o["x"], o["z"], o["yaw"]), 0.0, -2.2)  # docked: swing and rear-in-box both satisfied
    w.state = torch.tensor([[x, z, math.pi + o["yaw"], 0.0, 0.0, 0.0]])
    w.frame()
    ctx.update(truck_state(w.tel.row, w.tel.configs), Sc)
    assert int(ctx.env.next_cp[0]) == 3


# ---- scorer: route mode and obstacles (scenario frame, synthetic rows from test_scorer.Sim) ----
def test_scorer_route_mode_checkpoints_and_pullups():
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from test_scorer import RIG, SPEC, Sim
    spec = copy.deepcopy(SPEC)
    spec["failure"]["time_limit_s"] = 20.0  # shorter than the route phase: the limit counts from the set-up
    s = Sim()
    for i in range(80):  # route: forward 4 m, reverse 4 m, forward 4 m (two direction changes)
        x = 20 + (i if i < 40 else 80 - i if i < 80 else i - 80) * 0.1
        s.add(x, 30, -math.pi / 2, v=0.5 if i < 40 else -0.5, dt=0.2, **{"cmd.route": 1})
    for i in range(40):
        s.add(20 + i * 0.1, 30, -math.pi / 2, v=0.5, dt=0.2, **{"cmd.route": 1})
    s.add(18 - spec["rig"]["trailer"]["L2"] + spec["rig"]["tractor"]["hitch_offset"], 10, -math.pi / 2,
          **{"cmd.route": 0})  # set-up pose: handoff
    s.add(8, 8, -math.pi / 2 - 0.9, 0.2, **{"cmd.route": None})  # a row without the column keeps the phase
    s.back(5, -13.5, **{"cmd.route": 0})
    s.stop()  # no cmd.route column: stays in the docking phase
    r = score_rows(s.rows, spec, RIG, "scenario", "recover")
    assert r["route_mode"] and r["outcome"] == "success"
    assert [c["id"] for c in r["checkpoints"]] == ["C0", "C1", "C2", "C3"]
    assert r["checkpoints"][0]["pose"][1] == pytest.approx(30.0, abs=0.1)  # C0 = where the attempt began
    assert r["pull_ups"] == 0 and r["setup_s"] == pytest.approx(r["checkpoints"][1]["t"])
    assert r["setup_s"] > 20.0 and r["dock_time_s"] < 20.0 and r["time_s"] > 25.0
    # the same rows without cmd.route: old rules (C1 = trailer swing, the route's direction changes are pull-ups)
    old = [{k: v for k, v in row.items() if k != "cmd.route"} for row in s.rows]
    o = score_rows(old, spec | {"failure": {**spec["failure"], "time_limit_s": 300.0}}, RIG, "scenario", "recover")
    assert not o["route_mode"] and o["pull_ups"] == 1


def test_scorer_route_phase_only_hard_hitch_rescues():
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from test_scorer import RIG, SPEC, Sim
    spec = copy.deepcopy(SPEC)
    spec["rescue"] = {"max_pullups_per_segment": 1, "max_segment_s": 5.0, "hard_hitch": 1.2}
    s = Sim()
    for k in range(3):  # three direction changes, 30 s: neither pull-ups nor segment time rescue while routing
        for i in range(30):
            s.add(20 + (i if k % 2 == 0 else 30 - i) * 0.1, 30, -math.pi / 2, v=0.5 if k % 2 == 0 else -0.5,
                  dt=0.33, **{"cmd.route": 1})
    r = score_rows(s.rows, spec, RIG, "scenario", "recover")
    assert r["rescues"] == 0 and r["outcome"] == "incomplete" and r["pull_ups"] == 0
    s.add(20, 30, -math.pi / 2, 1.3, **{"cmd.route": 1})  # folded past hard_hitch while routing
    r = score_rows(s.rows, spec, RIG, "scenario", "recover")
    assert r["rescue_events"][0]["reason"] == "hard_hitch" and r["rescue_events"][0]["to"] == "C0"


@pytest.mark.parametrize("ob", [{"type": "rect", "center": [12.0, 30.0], "yaw": 0.3, "half_length": 1.0,
                                 "half_width": 0.5},
                                {"type": "circle", "center": [12.0, 30.0], "radius": 0.8}])
def test_scorer_obstacle_is_an_encroachment(ob):
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from test_scorer import RIG, SPEC, Sim
    spec = copy.deepcopy(SPEC)
    spec["obstacles"] = [{"type": "circle", "center": [-20.0, -15.0], "radius": 0.5}, ob]
    s = Sim()
    for i in range(40):  # trailer axle from x = 4 to x = 20 along z = 30: the trailer body sweeps over (12, 30)
        s.add(4 + i * 0.4, 30, -math.pi / 2)
    r = score_rows(s.rows, spec, RIG, "scenario", "recover")
    hits = [p for p in r["penalties"] if p["reason"] == "encroachment"]
    assert r["encroachments"] == 1 and hits[0]["detail"].endswith(":obstacle1")
    r = score_rows(s.rows, spec | {"obstacles": []}, RIG, "scenario", "recover")
    assert r["encroachments"] == 0
    t = score_rows(s.rows, spec, RIG, "scenario", "terminate")
    assert t["failures"][0]["reason"] == "cone" and t["failures"][0]["detail"].endswith(":obstacle1")

