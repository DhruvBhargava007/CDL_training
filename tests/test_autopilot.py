"""Closed loop: runners + driver + scorer + resets on the fake ATS, whose plant is lofisim's kinematics."""
import json
import math
import socket
import subprocess
from pathlib import Path

import pyarrow.parquet as pq
import pytest
import yaml

from ats_bridge.scorer import load_scenario, score_file
from deploy import calibrate, coach, expert
from deploy.ats_driver import Abort, emergency_stop
from deploy.coach import KeysHuman

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "scenarios/alley_dock_v1.yaml"


def quiet(*_):
    pass


def spec_file(tmp_path, **failure):
    spec = yaml.safe_load(BASE.read_text())
    spec["failure"].update(failure)
    p = tmp_path / "spec.yaml"
    p.write_text(yaml.safe_dump(spec))
    return p, spec


def outdir(tmp_path, name):
    (d,) = (tmp_path / "out").glob(f"{name}_*")
    return d


def test_expert_planner_docks_and_logs(tmp_path):
    args = ["--scenario", str(BASE), "--sim", "--yard-confirmed", "--out", str(tmp_path / "out"), "--attempts", "2"]
    assert expert.main(args, show=quiet) == 0
    out = outdir(tmp_path, "expert")
    summary = json.loads((out / "summary.json").read_text())
    assert [r["outcome"] for r in summary["results"]] == ["success", "success"]
    r = summary["results"][0]
    assert abs(r["final"]["lateral_m"]) <= 0.25 and r["failures"] == [] and r["rescues"] == 0
    # attempt 2 started where attempt 1 ended (in the box) and routed to the set-up first: no drive-back, no
    # quickload (dock from anywhere)
    b = summary["results"][1]
    assert b["route"]["plans"] and b["setup_s"] > 0 and b["route"]["handoff_error"]["pos_m"] <= 1.5
    t = pq.read_table(out / "attempt_001.parquet")
    for c in ("cmd.steer", "cmd.aforward", "cmd.abackward", "cmd.want", "cmd.expert", "cmd.route", "segment",
              "event"):
        assert c in t.column_names
    speed = t["truck.speed"].to_pylist()
    assert max(abs(v) for v in speed) < 1.6 and min(speed) < -0.5  # reversing at creep speed
    meta = json.loads(pq.ParquetFile(out / "attempt_001.parquet").schema_arrow.metadata[b"attempt"])
    assert meta["device"] == "plugin" and meta["outcome"] == "success"


def test_rescore_logged_attempt(tmp_path):
    from deploy.ats_driver import truck_state
    from deploy.fake_ats import FakeATS
    from deploy.virtual import anchor, write_spec
    w = FakeATS()
    spec = anchor(load_scenario(BASE), truck_state(w.tel.row, w.tel.configs), w.tel.configs, "test")
    path = write_spec(spec, tmp_path)
    args = ["--scenario", str(path), "--sim", "--yard-confirmed", "--out", str(tmp_path / "out")]
    assert expert.main(args, show=quiet) == 0
    out = outdir(tmp_path, "expert")
    live = json.loads((out / "attempt_001.json").read_text())
    again = score_file(out / "attempt_001.parquet", load_scenario(path))
    assert again["outcome"] == live["outcome"] == "success"
    assert again["final"]["lateral_m"] == pytest.approx(live["final"]["lateral_m"], abs=1e-6)


def test_failure_quickloads_checkpoint_and_resumes(tmp_path):
    p, spec = spec_file(tmp_path, time_limit_s=45.0)
    spec["cones"]["positions"].append([15.3, 21.0])  # just behind the trailer: the first reverse touches it
    p.write_text(yaml.safe_dump(spec))
    args = ["--scenario", str(p), "--sim", "--yard-confirmed", "--out", str(tmp_path / "out"), "--reset",
            "checkpoint", "--rules", "terminate"]  # the pre-2026-11-25 rules: a cone is a failure
    assert expert.main(args, show=quiet) == 0
    r = json.loads((outdir(tmp_path, "expert") / "attempt_001.json").read_text())
    assert r["outcome"] == "timeout" and r["resets"] >= 2
    assert {f["reason"] for f in r["failures"]} >= {"cone"} and len(r["reset_s"]) == r["resets"]
    assert all(2.0 <= s < 6.0 for s in r["reset_s"])  # fake load: 1 s frame gap + 1 s paused
    t = pq.read_table(outdir(tmp_path, "expert") / "attempt_001.parquet")
    assert max(t["segment"].to_pylist()) == r["resets"]


def planner_with_fault(steps=80, value=-1.0, stop_hitch=math.inf):
    """The planner, except that right after C1 it steers hard for up to `steps` control steps (folds the hitch),
    stopping early once |hitch| >= stop_hitch."""
    from deploy import dock
    from lofisim.planner import steer
    state = {"n": 0, "ctx": None, "folded": False}
    real = dock.load_expert

    def load(spec, ctx=None):
        state["ctx"] = ctx
        return lambda obs: fault(obs)

    def fault(obs):
        # stop once |hitch| has reached `stop_hitch`: one fold, one rescue, then the planner
        if abs(math.atan2(obs["hitch_sin"], obs["hitch_cos"])) >= stop_hitch:
            state["folded"] = True
        if obs["next_is_c2"] > 0.5 and state["n"] < steps and not state["folded"]:
            state["n"] += 1
            return value
        return float(steer(state["ctx"].env)[0])
    return load, real, state


def test_rescue_drives_back_to_checkpoint_and_attempt_finishes(tmp_path):
    from deploy.ats_driver import truck_state
    from deploy.fake_ats import FakeATS
    from deploy.virtual import anchor
    w = FakeATS()
    p = tmp_path / "anchored.yaml"
    spec = anchor(load_scenario(BASE), truck_state(w.tel.row, w.tel.configs), w.tel.configs, "test")
    spec["rescue"]["hard_hitch"] = 0.85  # above the planner's 0.75 rad, below HumanSpeed's 0.9 pull-forward
    spec["failure"]["max_hitch"] = 0.8
    p.write_text(yaml.safe_dump(spec))
    # stop the fault at the jackknife warning: the steering lag still carries the hitch past the rescue limit
    load, real, state = planner_with_fault(stop_hitch=spec["failure"]["max_hitch"])
    expert.load_expert = load
    try:
        args = ["--scenario", str(p), "--sim", "--yard-confirmed", "--out", str(tmp_path / "out")]
        assert expert.main(args, show=quiet) == 0
    finally:
        expert.load_expert = real
    r = json.loads((outdir(tmp_path, "expert") / "attempt_001.json").read_text())
    assert 0 < state["n"] <= 80 and state["folded"] and r["rules"] == "recover" and r["reset_policy"] == "drive"
    assert r["outcome"] == "success" and r["rescues"] == 1
    assert r["rescue_events"][0]["reason"] == "hard_hitch" and r["rescue_events"][0]["to"] == "C1"
    assert [x["reason"] for x in r["penalties"]].count("jackknife") >= 1
    (rp,) = r["repositions"]  # the route drive-back to the set-up pose (C1 is the set-up in route mode)
    assert rp["status"] == "ok" and "C1" in rp["target"] and rp["error"]["pos_m"] <= 1.5
    assert r["score"]["total"] >= 1
    t = pq.read_table(outdir(tmp_path, "expert") / "attempt_001.parquet")
    rows = t.select(["segment", "phase", "truck.speed"]).to_pylist()
    rep = [x for x in rows if x["phase"] == "reposition"]
    assert rep and all(x["segment"] == 0 for x in rep) and max(abs(x["truck.speed"]) for x in rep) <= 1.05
    assert max(t["segment"].to_pylist()) == 1
    again = score_file(outdir(tmp_path, "expert") / "attempt_001.parquet", load_scenario(p))
    assert again["outcome"] == "success" and again["rescues"] == 1
    assert again["score"]["penalties"] == r["score"]["penalties"]


def test_quickload_reset_is_opt_in(tmp_path):
    args = ["--scenario", str(BASE), "--sim", "--yard-confirmed", "--out", str(tmp_path / "out"), "--reset",
            "quickload", "--attempts", "2"]
    assert expert.main(args, show=quiet) == 0
    s = json.loads((outdir(tmp_path, "expert") / "summary.json").read_text())
    assert [r["outcome"] for r in s["results"]] == ["success", "success"]
    assert s["results"][0]["reset_policy"] == "quickload"
    assert all(r["setup_s"] == pytest.approx(0.0, abs=0.5) for r in s["results"])  # quickloaded at the set-up


def test_ctrl_c_brakes_and_parks(tmp_path):
    calls = [0]

    def ex(obs):
        calls[0] += 1
        if calls[0] == 150:  # 15 s in, while moving
            raise KeyboardInterrupt
        return 0.0
    from deploy import dock
    seen = {}
    real = dock.setup

    def grab(a, show):
        d, spec, w = real(a, show)
        seen["w"] = w
        return d, spec, w
    dock_setup, expert.setup = expert.setup, grab
    try:
        code = expert.main(["--scenario", str(BASE), "--sim", "--yard-confirmed", "--out", str(tmp_path / "o")],
                           show=quiet, expert_fn=ex)
    finally:
        expert.setup = dock_setup
    w = seen["w"]
    assert code == 1 and w.parking and abs(float(w.state[0, 4])) < 0.05 and not w.inputs.armed


def test_coach_blends_sim_learner(tmp_path):
    args = ["--scenario", str(BASE), "--sim", "--yard-confirmed", "--out", str(tmp_path / "out"), "--human",
            "sim", "--theta", "0.6", "--lam", "0.7"]
    assert coach.main(args, show=quiet) == 0
    out = outdir(tmp_path, "coach")
    t = pq.read_table(out / "attempt_001.parquet").to_pylist()
    rows = [r for r in t if r.get("cmd.expert") is not None and r.get("cmd.lam_eff") is not None]
    assert rows and max(r["cmd.lam_eff"] for r in rows) == pytest.approx(0.7)
    # executed steering is the blend once lam has ramped up and the expert is fresh
    r = next(r for r in rows[len(rows) // 2:] if r["cmd.lam_eff"] == pytest.approx(0.7))
    assert r["cmd.steer"] == pytest.approx(0.7 * r["cmd.expert"] + 0.3 * r["cmd.human"], abs=0.25)
    s = json.loads((out / "summary.json").read_text())
    assert s["coach"] == "constant 0.7" and s["results"][0]["outcome"] in ("success", "timeout")


def test_coach_rbf_and_mia_sources(tmp_path):
    for extra in (["--coach", "rbf", "--attempts", "2"], ["--coach", "mia"]):
        out = tmp_path / extra[1]
        args = ["--scenario", str(BASE), "--sim", "--yard-confirmed", "--out", str(out), "--theta", "0.9", *extra]
        assert coach.main(args, show=quiet) == 0


def test_keys_human_ramps_and_centres():
    held = {38: True, 37: False}
    k = KeysHuman(probe=lambda c: held[c])
    for _ in range(60):
        h = k.tick(1 / 60)
    assert h == pytest.approx(0.6)  # j = left = positive
    held[38] = False
    for _ in range(60):
        h = k.tick(1 / 60)
    assert h == 0.0


def test_calibrate_sim_stays_inside(tmp_path):
    assert calibrate.main(["--sim", "--yard-confirmed", "--out", str(tmp_path), "--cycles", "2"], show=quiet) == 0
    (out,) = tmp_path.glob("plugin_*")
    plan = json.loads((out / "plan.json").read_text())["segments"]
    assert not any("abort" in s for s in plan)
    names = {s["name"] for s in plan if "travelled_m" in s}
    assert {"fwd_step_left", "fwd_sweep", "rev_step_left", "rf0_rev", "rf1_fwd"} <= names
    t = pq.read_table(out / "attempt_001.parquet")
    hitch = [abs(h) for h in t["hitch"].to_pylist() if h is not None]
    assert max(hitch) < math.radians(50)
    x, z = t["truck.world.placement.x"].to_pylist(), t["truck.world.placement.z"].to_pylist()
    assert max(math.dist((a, b), (x[0], z[0])) for a, b in zip(x, z)) < 30
    assert set(t["segment"].to_pylist()) >= {0, 5} and max(abs(v) for v in t["truck.speed"].to_pylist()) < 2.0


def test_refuses_without_yard_confirmation(tmp_path):
    with pytest.raises(SystemExit):
        expert.main(["--scenario", str(BASE), "--sim", "--out", str(tmp_path)], show=quiet)
    with pytest.raises(SystemExit):
        calibrate.main(["--sim", "--out", str(tmp_path)], show=quiet)


def test_unanchored_scenario_is_refused_in_game(tmp_path):
    from deploy.dock import DockRunner
    from deploy.fake_ats import FakeATS
    w = FakeATS()
    with pytest.raises(Abort, match="world_origin"):
        DockRunner(w.driver(), load_scenario(BASE), None, tmp_path)


# ---- the Python emergency stop against the real plugin in the C++ fake host ----
B = ROOT / "plugin/input/build"
LIB = next((p for p in (B / "cdl_input.dylib", B / "cdl_input.so") if p.exists()), None)


@pytest.mark.skipif(LIB is None, reason="input plugin not built")
def test_stop_cli_path_disarms_and_parks_via_plugin():
    import os
    import time

    from deploy.input_client import InputClient
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    p = subprocess.Popen([B / "fake_input_host", LIB], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                         env={**os.environ, "CDL_INPUT_PORT": str(port)})
    try:
        time.sleep(0.3)
        with InputClient(port=port) as runner, InputClient(port=port) as stopper:
            runner.arm()
            for _ in range(30):
                runner.live(0.2, aforward=0.1)
                time.sleep(0.01)
            emergency_stop(stopper, None, show=quiet)  # telemetry held by the runner: plugin fail-safe
            time.sleep(0.6)
            st = stopper.status()
            assert st["state"] == "disarmed" and st["park"] == "engaged" and st["telemetry"]["parking"]
    finally:
        p.kill()
        p.wait()


@pytest.mark.parametrize("rig", ["yaml", "vnl_53ft"])
def test_drive_back_in_fake_ats(rig):
    """From the end of an attempt (in the box) to C0, and from mid-attempt poses to the C1 / C2 poses, for the
    YAML rig and the measured VNL + 53 ft rig (calibration/RESULTS.md)."""
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from driveback_util import RIGS, cases, run_case
    spec, cs = cases(RIGS[rig], n_env=1, seed=0)
    assert [c[1] for c in cs] == ["C0", "C1", "C2"]
    for pose, name, tractor in cs:
        r = run_case(spec, pose, name, tractor)
        assert r["status"] == "ok", (name, r)
        assert r["error"]["pos_m"] <= 1.0 and abs(r["error"]["yaw_deg"]) <= 5 and abs(r["error"]["hitch_deg"]) <= 5
        assert r["plan"]["feasible"] and r["legs"] <= 8


def test_legacy_driveback_flag(tmp_path):
    """--driveback legacy keeps the old deploy.reposition drive-back for rescues."""
    from deploy.ats_driver import truck_state
    from deploy.fake_ats import FakeATS
    from deploy.virtual import anchor
    w = FakeATS()
    p = tmp_path / "anchored.yaml"
    spec = anchor(load_scenario(BASE), truck_state(w.tel.row, w.tel.configs), w.tel.configs, "test")
    spec["rescue"]["hard_hitch"] = 0.85
    spec["failure"]["max_hitch"] = 0.8
    p.write_text(yaml.safe_dump(spec))
    load, real, _state = planner_with_fault(stop_hitch=spec["failure"]["max_hitch"])
    expert.load_expert = load
    try:
        args = ["--scenario", str(p), "--sim", "--yard-confirmed", "--out", str(tmp_path / "out"), "--driveback",
                "legacy"]
        assert expert.main(args, show=quiet) == 0
    finally:
        expert.load_expert = real
    r = json.loads((outdir(tmp_path, "expert") / "attempt_001.json").read_text())
    (rp,) = r["repositions"]
    assert r["rescues"] == 1 and rp["target"] == "C1" and "plan" in rp and rp["status"] == "ok"


def test_drive_back_gives_up_with_clear_status(tmp_path):
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from driveback_util import cases, run_case

    from deploy.reposition import RepositionConfig, require
    spec, cs = cases(None, n_env=1, seed=0)
    pose, name, tractor = cs[0]
    r = run_case(spec, pose, name, tractor, RepositionConfig(max_legs=1, pos_tol=0.01))
    assert r["status"] == "gave_up" and r["legs"] == 2
    with pytest.raises(Abort, match="drive-back to C0 failed"):
        require(r)
