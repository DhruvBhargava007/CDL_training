"""Learner direction control (deploy.coach --direction keys) against the in-process fake ATS, with scripted keys."""
import json
import math
from pathlib import Path

import pyarrow.parquet as pq
import pytest
import yaml

from deploy import coach, keycheck
from deploy.ats_driver import Abort, DriverConfig
from deploy.coach import MAC_KEYCODES, KeysDirection, parse_keys
from deploy.fake_ats import FakeATS

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "scenarios/alley_dock_v1.yaml"
UP, DOWN, SPACE = MAC_KEYCODES["up"], MAC_KEYCODES["down"], MAC_KEYCODES["space"]


def quiet(*_):
    pass


class Script:
    """Scripted key state: [(t_end, {held codes})...], time from the first query; nothing held after the end."""

    def __init__(self, plan):
        self.plan, self.t0, self.t = plan, None, 0.0

    def at(self, now):
        self.t0 = now if self.t0 is None else self.t0
        self.t = now - self.t0

    def __call__(self, code):
        return code in next((held for end, held in self.plan if self.t < end), set())


class ScriptedDirection(KeysDirection):
    """KeysDirection whose clock is the telemetry receive time (the fake's simulated clock)."""

    def __init__(self, plan, stop=None):
        self.script = Script(plan)
        super().__init__(stop=stop, probe=self.script)

    def want(self, st=None, auto=0):
        self.script.at(st.mono)
        return super().want(st, auto)

    def guard(self, st=None):
        self.script.at(st.mono)
        return super().guard(st)


def spec_file(tmp_path, time_limit=40.0, **rescue):
    spec = yaml.safe_load(BASE.read_text())
    spec["failure"]["time_limit_s"] = time_limit
    spec.setdefault("rescue", {}).update(rescue)
    p = tmp_path / "spec.yaml"
    p.write_text(yaml.safe_dump(spec))
    return p


def run_coach(tmp_path, plan, extra=(), stop=None, **spec_kw):
    out = tmp_path / "out"
    args = ["--scenario", str(spec_file(tmp_path, **spec_kw)), "--sim", "--yard-confirmed", "--out", str(out),
            "--human", "sim", "--theta", "0.9", "--lam", "1.0", "--direction", "keys", *extra]
    src = ScriptedDirection(plan, stop)
    code = coach.main(args, show=quiet, direction=src)
    (d,) = out.glob("coach_*")
    return code, d, src


def attempt_rows(d):
    return [r for r in pq.read_table(d / "attempt_001.parquet").to_pylist() if r["phase"] == "attempt"]


def script_times(src, rows):
    """Row times on the key script's clock (the fake stamps wall_us = (1.8e9 + its clock) * 1e6)."""
    return [r["wall_us"] / 1e6 - 1.8e9 - src.script.t0 for r in rows]


PLAN = [(0.5, set()), (8.5, {DOWN}), (11.0, set()), (16.0, {UP}), (17.0, set()), (19.0, {UP, DOWN}),
        (24.0, {DOWN}), (40.0, set())]


def test_learner_reverses_pulls_up_and_stops_on_release(tmp_path):
    code, d, src = run_coach(tmp_path, PLAN)
    assert code == 0
    rows = attempt_rows(d)
    t = script_times(src, rows)
    want = [r["cmd.want"] for r in rows]
    v = [r["truck.speed"] for r in rows]
    gear = [r["truck.displayed.gear"] for r in rows]

    def during(a, b):
        return [i for i, ti in enumerate(t) if a <= ti < b]
    # the lever follows the keys; both held = stop
    assert {want[i] for i in during(1.0, 8.4)} == {-1}
    assert {want[i] for i in during(11.2, 15.9)} == {1}
    assert {want[i] for i in during(17.2, 18.9)} == {0}
    # reversed, then drove forward (a pull-up), then reversed again
    assert min(v[i] for i in during(4, 8.5)) < -0.5
    assert max(v[i] for i in during(13, 16)) > 0.5
    assert min(v[i] for i in during(21, 24)) < -0.5
    # release stops: standstill within 2.5 s of letting go, and held there
    assert all(abs(v[i]) < 0.05 for i in during(8.5 + 2.0, 11.0))
    assert all(abs(v[i]) < 0.05 for i in during(16.0 + 2.0, 19.0))  # released, then both held
    assert all(abs(v[i]) < 0.05 for i in during(24.0 + 2.0, 39.0))
    # gear only changes at a standstill, and the speed cap holds
    for i in range(1, len(rows)):
        if gear[i] != gear[i - 1]:
            assert abs(v[i]) < 0.05
    assert {g for g in gear if g} >= {-1, 1}
    assert max(abs(x) for x in v) < 1.4
    s = json.loads((d / "summary.json").read_text())
    r = s["results"][0]
    assert s["direction"] == "keys" and r["outcome"] == "timeout"
    assert r["pull_ups"] == 1 and r["score"]["penalties"] >= 1  # the scorer counts the learner's pull-up


def test_keys_held_through_reset_are_ignored_until_released(tmp_path):
    # down is held from the very start (e.g. through the drive-back): nothing moves until it is let go
    plan = [(3.0, {DOWN}), (4.0, set()), (9.0, {DOWN})]
    code, d, src = run_coach(tmp_path, plan, time_limit=12.0)
    rows = attempt_rows(d)
    early = [r for r, t in zip(rows, script_times(src, rows)) if t < 3.0]
    assert code == 0 and {r["cmd.want"] for r in early} == {0} and all(abs(r["truck.speed"]) < 0.05 for r in early)
    assert min(r["truck.speed"] for r in rows) < -0.5


def test_speed_cap_holds_with_learner_direction(tmp_path):
    code, d, _ = run_coach(tmp_path, [(0.5, set()), (10.0, {DOWN})], ["--creep", "3.0", "--speed-cap", "0.6"],
                        time_limit=12.0)
    v = [r["truck.speed"] for r in attempt_rows(d)]
    assert code == 0 and min(v) < -0.4 and max(abs(x) for x in v) < 0.6 + 0.3


def test_rescue_stays_autopilot_and_keys_resume_after_release(tmp_path):
    # one pull-up per segment triggers the rescue: the autopilot drives back, then the learner carries on
    # after the pull-up: short reverse pulses for as long as the drive-back may take
    plan = PLAN[:4] + [p for k in range(40) for p in ((16.0 + 6 * k + 1, set()), (16.0 + 6 * k + 3, {DOWN}))]
    code, d, _ = run_coach(tmp_path, plan, max_pullups_per_segment=1, time_limit=90.0)
    assert code == 0
    r = json.loads((d / "summary.json").read_text())["results"][0]
    assert r["rescues"] == 1 and r["repositions"] and r["repositions"][0]["status"] == "ok"
    rows = pq.read_table(d / "attempt_001.parquet").to_pylist()
    assert any(x["phase"] == "reposition" for x in rows)
    after = [x for x in rows if x["phase"] == "attempt" and x["segment"] == 1]
    assert after and min(x["truck.speed"] for x in after) < -0.5  # the learner reversed again after the rescue


def test_stop_key_aborts_and_parks(tmp_path):
    code, d, _ = run_coach(tmp_path, [(0.5, set()), (4.0, {DOWN}), (5.0, {DOWN, SPACE})], stop="space")
    assert code == 2
    r = json.loads((d / "attempt_001.json").read_text())
    assert r["outcome"] == "aborted" and "emergency stop key" in r["abort"]


@pytest.mark.parametrize("what", ["geofence", "hitch", "stop"])
def test_driver_safety_with_key_direction(what):
    """Geofence, hitch cap and the stop key still end a learner-driven run with brake + parking brake."""
    w = FakeATS()
    d = w.driver(DriverConfig(geofence=3.0 if what == "geofence" else None,
                              hitch_cap=math.radians(4 if what == "hitch" else 50)))
    held = {DOWN}
    k = KeysDirection(stop="space", probe=lambda c: c in held)
    k.ready = True
    d.guards.append(k.guard)
    d.arm()
    d.set_anchor()
    with pytest.raises(Abort) as e:
        for i in range(60 * 30):
            if what == "stop" and i == 60 * 4:
                held.add(SPACE)
            d.tick(0.5 if what == "hitch" else 0.0, k.want(d.state()))
    assert {"geofence": "geofence", "hitch": "hitch", "stop": "stop key"}[what] in e.value.reason
    d.emergency(e.value)  # the guard must not fire again while stopping
    assert w.parking and abs(float(w.state[0, 4])) < 0.05 and not w.inputs.armed


def test_key_direction_lever():
    held = set()
    k = KeysDirection(probe=lambda c: c in held)
    assert k.want() == 0 and k.ready
    held |= {UP}
    assert k.want() == 1
    held ^= {UP, DOWN}
    assert k.want() == -1
    held |= {UP}
    assert k.want() == 0  # both = stop
    k.reset()
    assert k.want() == 0  # still held after a reset: ignored
    held.clear()
    assert k.want() == 0
    held.add(UP)
    assert k.want() == 1
    k.guard()  # no stop key configured: never aborts


def test_keys_flag_parsing():
    assert parse_keys("left,right") == ["left", "right"]
    assert parse_keys("Left, Right ,up,down", "keys") == ["left", "right", "up", "down"]
    assert parse_keys("j,l,i,k", "keys") == ["j", "l", "i", "k"]
    for bad, mode in (("left,right", "keys"), ("left", "auto"), ("left,right,up", "keys"),
                      ("left,right,up,pgdn", "keys"), ("left,left,up,down", "keys")):
        with pytest.raises(ValueError):
            parse_keys(bad, mode)
    assert (MAC_KEYCODES["left"], MAC_KEYCODES["right"], MAC_KEYCODES["down"], MAC_KEYCODES["up"]) == \
        (123, 124, 125, 126)
    assert len(set(MAC_KEYCODES.values())) == len(MAC_KEYCODES)


@pytest.mark.parametrize("args", [["--direction", "keys", "--keys", "left,right"],
                                  ["--human", "keys", "--keys", "left,nope"],
                                  ["--direction", "keys", "--keys", "left,right,up,down", "--stop-key", "up"]])
def test_coach_rejects_bad_keys_before_moving(args, tmp_path):
    with pytest.raises(SystemExit) as e:
        coach.main(["--scenario", str(BASE), "--sim", "--yard-confirmed", "--out", str(tmp_path), *args],
                   show=quiet)
    assert e.value.code == 2 and not list(tmp_path.iterdir())


def test_keycheck_checks_every_given_key(capsys):
    clock = [0.0]

    def tick(s):
        clock[0] += s
    held = {UP, DOWN, MAC_KEYCODES["left"], MAC_KEYCODES["right"]}
    assert keycheck.main([], probe=lambda c: c in held, clock=lambda: clock[0], sleep=tick) == 0
    assert "OK: all 4 keys" in capsys.readouterr().out
    held.discard(UP)
    assert keycheck.main(["--seconds", "1"], probe=lambda c: c in held, clock=lambda: clock[0], sleep=tick) == 1
    assert "NOT SEEN: up" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        keycheck.main(["--keys", "left,pgdn"])
