import argparse
import copy
import json
import math
from pathlib import Path

import pytest

from ats_bridge.geometry import local_to_world, wrap
from ats_bridge.liveview import LiveView
from ats_bridge.recorder import attempt_meta, flatten, load, write
from ats_bridge.scorer import Rig, Scorer, ScoringError, load_scenario, score_file, score_rows, to_local
from study import consent
from study.session import Quit, Session, participant_id

YAML = Path(__file__).resolve().parents[1] / "scenarios/alley_dock_v1.yaml"
SPEC = load_scenario(YAML)
SPEC["start"]["tractor_rear_axle"] = [18.0, 10.0]  # fixture pose, independent of scenario tuning
RIG = Rig.build(SPEC, None)
R = SPEC["rig"]
L2, OFF, OVER = R["trailer"]["L2"], R["tractor"]["hitch_offset"], R["trailer"]["rear_overhang"]
P = "world.placement"
CONFIGS = {  # axle centres at local z = 2 (tractor) and 5 (trailer), so offsets matter
    "truck": {"hook.position": [0, 1, 2 - OFF], "wheel.position[0]": [-1, 0, 2 - R["tractor"]["L1"]],
              "wheel.steerable[0]": True, "wheel.position[1]": [-1, 0, 2.0], "wheel.steerable[1]": False},
    "trailer.0": {"hook.position": [0, 1, 5 - L2], "wheel.position[0]": [-1, 0, 5.0]}}


class Sim:
    """Builds rows from the trailer axle pose and hitch, 20 Hz."""

    def __init__(self):
        self.rows, self.us = [], 1_000_000

    def add(self, x, z, yaw, hitch=0.0, v=0.0, paused=False, dt=0.05, **kw):
        self.us += int(dt * 1e6)
        ty = wrap(yaw - hitch)
        k = local_to_world(x, z, yaw, 0, -L2)  # kingpin
        a = local_to_world(*k, ty, 0, OFF)  # tractor rear axle, OFF behind the hitch
        self.rows.append({"wall_us": self.us, "paused_sim_us": self.us, "paused": paused, "truck.speed": v,
                          "trailer.connected": True, f"truck.{P}.x": a[0], f"truck.{P}.z": a[1],
                          f"truck.{P}.yaw": ty, f"trailer.{P}.x": x, f"trailer.{P}.z": z,
                          f"trailer.{P}.yaw": yaw, **kw})
        return self

    def back(self, z0, z1, n=60, **kw):
        for i in range(n):
            self.add(0, z0 + (z1 - z0) * i / (n - 1), math.pi, v=-0.5, **kw)
        return self

    def start(self):
        return self.add(18 - L2 + OFF, 10, -math.pi / 2)  # trailer axle with the tractor rear axle at (18, 10)

    def swing(self):
        return self.add(8, 8, -math.pi / 2 - 0.9, 0.2)

    def stop(self, x=0.0, yaw=math.pi, depth=17.0, n=25):
        for _ in range(n):
            self.add(x, -depth + OVER, yaw)
        return self


def run(s, spec=SPEC, rules="terminate"):  # most tests below check the pre-2026-11-25 failure geometry
    return score_rows(s.rows, spec, RIG, "scenario", rules)


def good():
    return Sim().start().swing().back(5, -13.5).stop()


def no_cones():
    spec = copy.deepcopy(SPEC)
    spec["cones"]["positions"] = []
    return spec


def test_success_orders_checkpoints_and_reports_errors():
    r = run(good())
    assert r["outcome"] == "success" and [c["id"] for c in r["checkpoints"]] == ["C0", "C1", "C2", "C3"]
    assert r["failures"] == [] and r["pull_ups"] == 0
    assert r["final"] == pytest.approx({"lateral_m": 0, "heading_rad": 0, "depth_m": 17}, abs=1e-9)
    assert r["start_error"]["yaw_rad"] == pytest.approx(0) and r["start_error"]["distance_m"] < 0.01
    t = [c["t"] for c in r["checkpoints"]]
    assert t == sorted(t)


def test_lateral_and_heading_sign():
    r = run(Sim().start().stop(x=0.1, yaw=math.pi - 0.02, n=1))
    assert r["final"]["heading_rad"] == pytest.approx(0.02)
    assert r["final"]["lateral_m"] == pytest.approx(0.1 - 0.0, abs=0.07) and r["final"]["lateral_m"] > 0


def test_checkpoints_cannot_be_skipped_or_taken_the_wrong_way():
    s = Sim().start()
    s.add(6, 8, -math.pi / 2 + 0.9)  # 52 deg, away from the dock
    assert [c["id"] for c in run(s)["checkpoints"]] == ["C0"]
    s = Sim().start()
    for _ in range(40):
        s.add(0, -3, math.pi, v=0.0)  # in the box: C1 and C2 fire in order, C3 does not (too shallow)
    assert [c["id"] for c in run(s)["checkpoints"]] == ["C0", "C1", "C2"]


@pytest.mark.parametrize("kw", [{"depth": 16.0}, {"depth": 18.2}, {"n": 15}, {"x": 0.6}, {"yaw": math.pi - 0.1}])
def test_final_stop_tolerances(kw):
    r = run(Sim().start().swing().back(5, -13).stop(**kw), no_cones())
    assert r["last_checkpoint"] == "C2" and r["outcome"] == "incomplete" and not r["failures"]


def test_final_stop_needs_continuous_hold():
    s = Sim().start().swing().back(5, -13.5)
    for _ in range(4):
        s.stop(n=15).add(0, -17 + OVER, math.pi, v=-0.2)
    assert run(s)["last_checkpoint"] == "C2"


def test_jackknife():
    lim = SPEC["failure"]["max_hitch"]
    for sign in (1, -1):
        assert not run(Sim().start().add(10, 8, -2.0, sign * (lim - 0.01)))["failures"]
        r = run(Sim().start().add(10, 8, -2.0, sign * (lim + 0.01)))
        assert r["failures"][0]["reason"] == "jackknife" and r["outcome"] == "failed"


def test_jackknife_across_yaw_wrap():
    assert not run(Sim().start().add(0, 8, -math.pi + 0.1, 0.2))["failures"]


def test_cone_uses_full_trailer_footprint():
    s = Sim().start()
    s.add(0.34, -1, math.pi)
    assert not run(s)["failures"]
    s.add(0.36, -1, math.pi)  # 1.85 - 0.2 - 1.3 = 0.35 m of clearance
    f = run(s)["failures"]
    assert f[0]["reason"] == "cone" and f[0]["detail"].startswith("trailer")


def test_cone_hit_by_tractor():
    spec = copy.deepcopy(SPEC)
    spec["cones"]["positions"] = [[18 + R["tractor"]["L1"] + R["tractor"]["front_overhang"] + 0.15, 10]]
    f = run(Sim().start(), spec)["failures"]
    assert f[0]["detail"] == "tractor:cone0"


@pytest.mark.parametrize("x,z,yaw,who", [(-21.5, 25, -math.pi / 2, "trailer"), (36, 25, -math.pi / 2, "tractor")])
def test_boundary_uses_body_ends(x, z, yaw, who):
    f = run(Sim().start().add(x, z, yaw))["failures"]  # the axle itself is still inside
    assert (f[0]["reason"], f[0]["detail"]) == ("boundary", who) if who == "tractor" else f == []
    if who == "trailer":
        f = run(Sim().start().add(x - 1, z, yaw))["failures"]
        assert (f[0]["reason"], f[0]["detail"]) == ("boundary", "trailer")


def test_concave_boundary_edge_through_body():
    spec = no_cones()  # a thin notch into the yard crosses the trailer between its corners
    spec["yard"]["polygon"] = [[-25, -20], [50, -20], [50, 32], [8, 32], [7.9, 9], [7.8, 32], [-25, 32]]
    assert run(Sim().start(), spec)["failures"][0]["reason"] == "boundary"


def test_timeout_and_paused_time():
    s = Sim().start()
    for _ in range(700):
        s.add(6.1, 10, -math.pi / 2, paused=True, dt=1)  # 700 s paused
    s.add(6.1, 10, -math.pi / 2)
    r = run(s)
    assert r["time_s"] == 0 and not r["failures"] and r["paused_frames"] == 700
    for _ in range(301):
        s.add(6.1, 10, -math.pi / 2, dt=1)
    r = run(s)
    assert r["outcome"] == "timeout" and r["failures"][-1]["reason"] == "timeout"
    assert r["time_s"] == pytest.approx(301)


def test_wall_fallback_caps_gaps_and_ignores_timer_restart():
    s = Sim().start()
    s.add(6.1, 10, -math.pi / 2, dt=30, timer_restart=True)
    assert run(s)["time_s"] == pytest.approx(0.5)


def test_pull_ups():
    s = Sim().start()
    def drive(v, n):
        for _ in range(n):
            s.add(6.1, 10, -math.pi / 2, v=v)
    drive(0.5, 20)  # forward before any reversing
    assert run(s)["pull_ups"] == 0
    drive(-0.5, 20)
    drive(0.1, 10)  # 5 cm of rolling
    drive(-0.5, 5)
    assert run(s)["pull_ups"] == 0
    drive(0.5, 20)
    drive(0.0, 5)
    drive(0.5, 20)  # same pull-up continues
    assert run(s)["pull_ups"] == 1
    drive(-0.5, 20)
    drive(0.5, 20)
    assert run(s)["pull_ups"] == 2


def test_speed_falls_back_to_pose():
    s = Sim().start().swing()
    s.back(5, 0, n=100)
    s.back(0, 4, n=100)
    for r in s.rows:
        r["truck.speed"] = None
    assert run(s)["pull_ups"] == 1


def test_missing_and_detached_trailer_frames_are_not_judged():
    s = Sim().start()
    s.add(0, -3, math.pi, **{f"trailer.{P}.x": None})
    s.add(0, -3, math.pi, **{"trailer.connected": False})
    s.add(0, -3, math.pi, **{f"truck.{P}.yaw": math.nan})
    r = run(s)
    assert r["invalid_frames"] == 3 and r["last_checkpoint"] == "C0"


def test_world_origin():
    with pytest.raises(ScoringError, match="world_origin is null"):
        Scorer(SPEC, RIG)
    spec = copy.deepcopy(SPEC)
    spec["world_origin"] = o = {"x": 10000.0, "z": -5000.0, "yaw": 0.7}
    s = good()
    for r in s.rows:
        for b in ("truck", "trailer"):
            x, z = local_to_world(o["x"], o["z"], o["yaw"], r[f"{b}.{P}.x"], r[f"{b}.{P}.z"])
            r |= {f"{b}.{P}.x": x, f"{b}.{P}.z": z, f"{b}.{P}.yaw": wrap(r[f"{b}.{P}.yaw"] + o["yaw"])}
    r = score_rows(s.rows, spec, RIG)
    assert r["outcome"] == "success" and r["final"]["depth_m"] == pytest.approx(17)
    assert to_local(3, 4, 0.5, *local_to_world(3, 4, 0.5, 1, 2)) == pytest.approx((1, 2))


def test_rig_from_configs_and_missing():
    rig = Rig.build(SPEC, CONFIGS)
    assert (rig.tractor_axle, rig.trailer_axle) == (2, 5)
    tr = R["trailer"]  # body length from the YAML (overhangs not measured: 15.76 m with the calibrated L2)
    assert rig.trailer_rear - rig.trailer_front == pytest.approx(tr["front_overhang"] + tr["L2"] + tr["rear_overhang"])
    t = SPEC["rig"]["tractor"]
    assert rig.tractor_front == pytest.approx(2 - t["L1"] - t["front_overhang"])
    with pytest.raises(ScoringError, match="rig geometry missing"):
        Rig.build(SPEC, {"truck": {}})


def shift(rows):
    """Axle-centre poses -> body-origin poses for CONFIGS."""
    out = []
    for r in copy.deepcopy(rows):
        for b, lz in (("truck", 2), ("trailer", 5)):
            x, z = local_to_world(r[f"{b}.{P}.x"], r[f"{b}.{P}.z"], r[f"{b}.{P}.yaw"], 0, -lz)
            r |= {f"{b}.{P}.x": x, f"{b}.{P}.z": z}
        out.append(r)
    return out


def test_offline_parquet_matches_streaming(tmp_path):
    for configs, rows in ((CONFIGS, shift(good().rows)), ({}, good().rows)):
        f = tmp_path / f"{len(configs)}.parquet"
        write(f, rows, {}, configs, [])
        got, want = score_file(f, SPEC, "scenario"), run(good())
        assert got["outcome"] == "success" and got["time_s"] == pytest.approx(want["time_s"])
        assert got["final"] == pytest.approx(want["final"])
        with pytest.raises(ScoringError, match="world_origin"):
            score_file(f, SPEC)


def test_attempt_metadata_and_old_files(tmp_path):
    hello = {"game_name": "American Truck Simulator 1.62.2.2s", "plugin_version": "0.1.0"}
    f = tmp_path / "a.parquet"
    write(f, [{"a": 1}], hello, {}, [], attempt_meta(hello, device="wheel", notes="n"))
    a = load(f)[1]["attempt"]
    assert (a["game_version"], a["plugin_version"], a["device"]) == ("1.62.2.2s", "0.1.0", "wheel")
    import pyarrow as pa
    import pyarrow.parquet as pq
    for name, md in (("old", {"hello": json.dumps(hello)}), ("bare", None)):
        f = tmp_path / f"{name}.parquet"
        pq.write_table(pa.table({"a": [1]}).replace_schema_metadata(md), f)
        a = load(f)[1]["attempt"]
        assert a.get("device") is None and a["game_version"] == ("1.62.2.2s" if md else None)
    assert attempt_meta({"game_name": 'Fake "ATS"'})["game_version"] is None


def test_flatten_tolerates_null_pose():
    r = flatten({"t": "frame", "ch": {"truck.world.placement": [None] * 6, "trailer.connected": True,
                                      "trailer.world.placement": [0.0] * 6}})
    assert "hitch" not in r


def test_live_view():
    v = LiveView()
    cfg = {"t": "config", "id": "trailer.1", "attrs": {}}
    assert v.feed(cfg, 0) is None
    full = {**cfg, "attrs": {"a": 1}}
    assert v.feed(full, 0) and v.feed(full, 0) is None
    assert v.feed(cfg, 0)  # cleared: worth one line
    assert v.feed({"t": "state", "paused": True}, 0) is None
    fr = {"t": "frame", "paused": True, "ch": {}}
    assert v.feed(fr, 0) == "waiting: paused" and v.feed(fr, 5) is None and v.feed(fr, 11)
    fr = {**fr, "paused": False}
    assert "loading" in v.feed(fr, 12)
    fr = {**fr, "ch": {"truck.world.placement": [1, 2, 3, 0, 0, 0], "truck.speed": -0.5}}
    line = v.feed(fr, 13)
    assert "v=-0.50" in line and "hitch=n/a" in line and "nan" not in line
    assert v.feed(fr, 14) is None
    assert v.feed({**fr, "ch": {**fr["ch"], "truck.speed": -1}}, 14)


def test_consent_and_participant_id():
    shown = []
    assert consent.ask(read=lambda _: "no", show=shown.append) is None
    assert "IRB-APPROVED WORDING" in shown[0] and "PLACEHOLDER" in shown[0]
    assert consent.ask(read=lambda _: "i agree", show=shown.append)["placeholder_text"]
    assert participant_id("P001") == "P001"
    for bad in ("Jane", "P1", "a@b.c", "P001/../x", "P001\n"):
        with pytest.raises(argparse.ArgumentTypeError):
            participant_id(bad)


class FakeReset:
    def __init__(self):
        self.names = []

    def begin(self, name):
        self.names.append(name)

    def poll(self):
        return True


class FakeConsole:
    def __init__(self, lines=()):
        self.lines = list(lines)

    def poll(self):
        line = self.lines.pop(0) if self.lines else None
        if line == "q":
            raise Quit
        return line

    def clear(self):
        pass


def messages(rows):
    yield {"t": "hello", "game_name": "American Truck Simulator 1.62.2.2s", "plugin_version": "0.1.0"}
    for k, v in CONFIGS.items():
        yield {"t": "config", "id": k, "attrs": v}
    for r in rows:
        ch = {k: v for k, v in r.items() if k in ("truck.speed", "trailer.connected")}
        for b in ("truck", "trailer"):
            q = {k: r[f"{b}.{P}.{k}"] for k in ("x", "z", "yaw")}
            ch[f"{b}.{P}"] = [q["x"], 0.0, q["z"], q["yaw"], 0.0, 0.0]
        yield {"t": "frame", "seq": 0, **{k: r[k] for k in ("wall_us", "paused_sim_us", "paused")}, "ch": ch}


def session(tmp_path, rows, n=1, lines=()):
    s = Session(messages(shift(rows)), SPEC, tmp_path / "s", "P001", n, FakeReset(), FakeConsole(lines),
                "scenario", "wheel", show=lambda *_: None)
    return s, s.run({"consent": {"agreed": True}})


def test_session_resets_to_previous_checkpoint_and_offline_agrees(tmp_path):
    # study.session with the default recover-first rules: a cone is a penalty; a hard-hitch rescue returns to C2
    s = Sim().start().start().swing()
    s.add(0, -1, math.pi).add(0.5, -1, math.pi)  # C2, then a cone: penalty, the attempt goes on
    s.add(0.5, -1, math.pi, 1.7)  # |hitch| > rescue.hard_hitch: rescue to C2
    s.add(0, -1, math.pi, paused=True)  # back at C2: not scored or timed
    s.add(0, -1, math.pi, dt=40)
    s.back(-1, -13.5).stop(n=21)
    s.start().start().add(10, 8, -2.0, 1.2)  # second attempt: jackknife warning only, then the game closes
    ses, res = session(tmp_path, s.rows, 3)
    assert ses.reset.names == [f"alley_dock_v1_{c}" for c in ("C0", "C2", "C0")]
    assert [r["outcome"] for r in res] == ["success", "disconnected"]
    assert res[0]["rescues"] == 1 and res[0]["rescue_events"][0]["reason"] == "hard_hitch"
    assert [p["reason"] for p in res[0]["penalties"]] == ["encroachment", "jackknife"] and res[0]["failures"] == []
    assert [p["reason"] for p in res[1]["penalties"]] == ["jackknife"]
    assert res[0]["time_s"] < 10
    out = tmp_path / "s"
    js = json.loads((out / "attempt_001.json").read_text())
    assert js["attempt"]["participant"] == "P001" and js["attempt"]["game_version"] == "1.62.2.2s"
    off = score_file(out / "attempt_001.parquet", SPEC, "scenario")
    assert off["outcome"] == "success" and off["time_s"] == pytest.approx(res[0]["time_s"])
    assert off["penalties"] == js["result"]["penalties"] and off["score"] == js["result"]["score"]
    t, meta = load(out / "attempt_001.parquet")
    assert set(t["segment"].to_pylist()) == {0, 1} and "encroachment" in t["event"].to_pylist()
    assert any(e.get("reason") == "hard_hitch" for e in meta["events"])
    assert json.loads((out / "session.json").read_text())["outcomes"] == ["success", "disconnected"]


def test_session_abandon_and_quit_still_save(tmp_path):
    rows = Sim().start().start().start().start().start().start().start().rows
    _, res = session(tmp_path, rows, 3, [None, "a", "q"])
    assert [r["outcome"] for r in res] == ["abandoned", "quit"]
    assert (tmp_path / "s/attempt_001.parquet").exists() and (tmp_path / "s/attempt_002.json").exists()


def test_session_refuses_null_origin(tmp_path):
    with pytest.raises(ScoringError, match="world_origin"):
        Session([], SPEC, tmp_path, "P001", 1, FakeReset(), FakeConsole())
