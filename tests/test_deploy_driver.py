"""Driver, quicksave/quickload, latency and anchoring against the in-process fake ATS (lofisim plant)."""
import itertools
import math

import pytest
import yaml

from ats_bridge.scorer import Rig, Scorer, load_scenario
from deploy.ats_driver import Abort, DriverConfig, QuickSlot, edge_delays, latency, truck_state
from deploy.fake_ats import FakeATS
from deploy.virtual import AnchorError, anchor, geofence, origin_for, start_pose_world, write_spec

SPEC = load_scenario("scenarios/alley_dock_v1.yaml")


@pytest.fixture
def world():
    return FakeATS()


def test_speed_hold_and_gear_only_at_standstill(world):
    d = world.driver(DriverConfig(geofence=40))
    d.arm()
    d.set_anchor()
    speeds = []
    d.watch(lambda r: speeds.append(r["truck.speed"]))
    s, st = d.drive(1, 8.0)
    steady = speeds[len(speeds) // 3: 2 * len(speeds) // 3]
    assert abs(sum(steady) / len(steady) - 1.0) < 0.15 and max(speeds) < 1.4
    assert st.v == 0 and st.gear == 1 and s >= 8.0
    s, st = d.drive(-1, 3.0)
    assert st.gear == -1 and min(speeds) > -1.4
    presses = [(t, n) for t, n in world.inputs.pressed if n in ("gearreverse", "geardrive", "parkingbrake")]
    assert [n for _, n in presses] == ["parkingbrake", "gearreverse"]
    d.stop(park=True)
    assert d.state().parking


def test_presses_only_at_standstill_during_direction_changes(world):
    d = world.driver(DriverConfig(geofence=40))
    d.arm()
    log = []
    orig = world.button

    def spy(name):
        log.append((name, float(world.state[0, 4])))
        orig(name)
    world.button = spy
    for direction in (1, -1, 1, -1):
        d.drive(direction, 2.0)
    assert [n for n, _ in log].count("gearreverse") == 2 and [n for n, _ in log].count("geardrive") == 1
    assert all(abs(v) < 0.05 for _, v in log)


@pytest.mark.parametrize("what", ["geofence", "hitch", "pause", "stale", "overspeed"])
def test_safety_aborts_then_parks(world, what):
    cfg = DriverConfig(geofence=3.0 if what == "geofence" else None,
                       hitch_cap=math.radians(4) if what == "hitch" else math.radians(50))
    d = world.driver(cfg)
    d.arm()
    d.set_anchor()
    with pytest.raises(Abort) as e:
        if what == "pause":
            d.drive(1, 1.0)
            world.button("pause")
            d.drive(1, 5.0)
        elif what == "stale":
            world.frame = lambda: None  # telemetry stops
            d.drive(1, 5.0)
        elif what == "overspeed":
            d.drive(1, 1.0)
            world.state[0, 4] = 3.0
            world.frame()
            d.tick(0.0, 1)
        else:
            d.drive(-1, 20.0, lambda s, st: 0.5)
    assert {"geofence": "geofence", "hitch": "hitch", "pause": "pause", "stale": "stale",
            "overspeed": "overspeed"}[what] in e.value.reason
    d.emergency(e.value)
    assert not d.armed and not world.inputs.armed
    if what in ("pause", "stale"):
        assert world.inputs.park_requests == 1  # cannot hold the session: plugin fail-safe parks
    else:
        assert world.state[0, 4] == 0 and world.parking


def test_external_disarm_is_followed_by_brake_and_park(world):
    d = world.driver(DriverConfig())
    d.arm()
    for _ in range(240):
        st = d.tick(0.0, 1)
    assert st.v > 0.5
    world.inputs.disarm()  # `python -m deploy.stop` from another terminal
    with pytest.raises(Abort) as e:
        for _ in range(30):
            d.tick(0.0, 1)
    assert e.value.external
    d.emergency(e.value)  # re-arms only to brake: that is what the stop asked for
    assert world.parking and abs(float(world.state[0, 4])) < 0.05 and not world.inputs.armed


def test_quicksave_quickload_restores_pose(world):
    d = world.driver(DriverConfig(geofence=40))
    d.arm()
    slot = QuickSlot(d)
    saved = slot.save("C0")
    assert saved.parking  # saved parked, so the reload cannot creep away
    d.drive(-1, 4.0, lambda s, st: 0.3)
    sec, evidence = slot.load("C0")
    st = d.state()
    assert math.dist((st.x, st.z), slot.pose[:2]) < 0.05 and evidence == "frame gap"
    assert 2.0 <= sec < 4.0 and d.armed  # load_time 1 s gap + 1 s paused
    with pytest.raises(Abort, match="holds"):
        slot.load("C2")
    d.drive(1, 1.0)  # drivable again: parking brake released, gear kept


def test_quickload_onto_same_spot_without_evidence():
    w = FakeATS(load_time=(0.0, 0.0))
    d = w.driver()
    d.arm()
    slot = QuickSlot(d)
    slot.save("C0")
    _sec, evidence = slot.load("C0")
    assert evidence in ("timer_restart", "none")


def test_edge_delays():
    rows = [{"wall_us": t * 1000, "x": v} for t, v in ((0, 0), (10, 0), (20, 0.2), (30, 0.3), (1000, 0.3),
                                                          (1010, 0.1), (1020, -0.3))]
    edges = [(5_000, 0.0, 0.3), (1_005_000, 0.3, -0.3)]
    assert edge_delays(edges, rows, "x") == [15.0, 15.0]
    assert edge_delays(edges, rows, "missing") == []


def test_latency_on_fake(world):
    d = world.driver()
    d.arm()
    out = latency(d, amp=0.3, hold=0.6, n=6)
    assert out["input"]["n"] == 6 and 0 < out["input"]["median_ms"] < 100
    assert out["effective"]["median_ms"] > out["input"]["median_ms"]  # game filter ramps after the input


def test_anchor_maps_truck_onto_start(world, tmp_path):
    st = truck_state(world.tel.row, world.tel.configs)
    spec = anchor(SPEC, st, world.tel.configs, "t")
    x, z, yaw = start_pose_world(spec)
    assert math.dist((x, z), (st.x, st.z)) < 1e-6 and abs(yaw - st.yaw) < 1e-9
    assert spec["rig"]["tractor"]["L1"] == pytest.approx(6.3) and spec["rig"]["trailer"]["L2"] == pytest.approx(12.2)
    sc = Scorer(spec, Rig.build(spec, world.tel.configs), "world")
    sc.feed(world.tel.row)
    assert sc.start_error["distance_m"] < 1e-6 and abs(sc.start_error["yaw_rad"]) < 1e-9
    path = write_spec(spec, tmp_path)
    assert load_scenario(path)["world_origin"] == spec["world_origin"]
    with pytest.raises(FileExistsError):
        write_spec(spec, tmp_path)
    (cx, cz), r = geofence(spec)
    assert r > 45 and all(math.dist((cx, cz), p) < r for p in spec["virtual"]["yard_world"])
    assert yaml.safe_load(path.read_text())["status"] == "virtual"


def test_anchor_refuses_unready_rig(world):
    st = truck_state(world.tel.row, world.tel.configs)
    for bad, msg in (({"hitch": 0.2}, "straight"), ({"parking": False}, "parking"), ({"hitch": None}, "trailer")):
        with pytest.raises(AnchorError, match=msg):
            anchor(SPEC, type(st)(**{**st.__dict__, **bad}), world.tel.configs, "t")


def test_origin_round_trip():
    from ats_bridge.scorer import to_local
    o = origin_for((32.0, 21.0), -math.pi / 2, 500.0, -300.0, 2.0)
    assert to_local(*o, 500.0, -300.0) == pytest.approx((32.0, 21.0))


@pytest.mark.parametrize("args", [["status"], ["steer", "--value", "0.3", "--seconds", "0.5"],
                                  ["creep", "--direction", "forward", "--yard-confirmed"],
                                  ["creep", "--direction", "reverse", "--yard-confirmed"],
                                  ["drive", "--direction", "reverse", "--distance", "1.5", "--yard-confirmed"],
                                  ["latency", "--edges", "4", "--hold", "0.5"], ["stop"],
                                  ["save", "--yard-confirmed"]])
def test_cli_dry_runs(args, capsys):
    from deploy.ats_driver import main
    assert main([*args, "--sim"]) == 0
    out = capsys.readouterr().out
    assert "ABORT" not in out and out.strip()


def test_cli_refuses_motion_without_confirmation():
    from deploy.ats_driver import main
    with pytest.raises(SystemExit):
        main(["drive", "--direction", "forward", "--sim"])


def test_rate_steering_closes_loop_on_effective_steering():
    """ATS's semantical steering mix is a rate command with +u = right (measured 2026-11-25)."""
    from types import SimpleNamespace

    from deploy.ats_driver import Driver, DriverConfig
    d = Driver(None, None, DriverConfig())
    st = SimpleNamespace(steer_eff=0.0)
    assert d.steer_command(0.2, st) < 0  # left target -> negative (leftward) rate
    assert d.steer_command(-0.2, st) > 0
    assert d.steer_command(0.001, st) == 0.0  # deadband holds
    assert d.steer_command(5.0, st) == -1.0
    assert d.steer_command(0.3, SimpleNamespace(steer_eff=None)) == 0.0
    # simulate the plant: eff' = -0.47 u
    eff = 0.75
    for _ in range(240):
        eff += -0.47 * d.steer_command(0.0, SimpleNamespace(steer_eff=eff)) / 60
    assert abs(eff) < 0.01
    assert Driver(None, None, DriverConfig(steer_mode="position")).steer_command(0.3, st) == 0.3



# ---- button presses: confirmed in telemetry and retried (ATS 2026-11-25: held, dropped and busy presses)
def updown_driver(world, **kw):
    import dataclasses

    from deploy.ats_driver import Driver
    cfg = dataclasses.replace(DriverConfig(geofence=40, **kw), steer_mode="position", shift_mode="updown")
    return Driver(world.inputs, world.tel, cfg, clock=world.clock, sleep=world.sleep, show=lambda *_: None,
                  wall_us=world.wall_us)


def test_dropped_gear_press_is_retried_until_telemetry_confirms(world):
    d = world.driver(DriverConfig(geofence=40))
    d.arm()
    d.set_parking(False)
    world.inputs.drop = 1  # the plugin accepts the first gearreverse but the game ignores it
    s, st = d.drive(-1, 1.0)
    assert st.gear == -1 and s >= 1.0
    assert [n for _, n in world.inputs.dropped] == ["gearreverse"]
    ok = [t for t, n, r in d.press_log if n == "gearreverse" and r == "ok"]
    assert len(ok) == 2 and ok[1] - ok[0] >= DriverConfig().shift_timeout - 1e-6


def test_dropped_parking_press_is_retried(world):
    d = world.driver(DriverConfig(geofence=40))
    d.arm()
    world.inputs.drop = 1
    d.set_parking(False)
    assert not d.state().parking and len(world.inputs.dropped) == 1
    d.set_parking(True)
    assert d.state().parking


def test_busy_press_is_never_taken_as_done(world):
    d = world.driver(DriverConfig(geofence=40))
    d.arm()
    world.inputs.busy = 2  # two refusals ("busy", a pulse still held) before the plugin takes it
    d.set_parking(False)
    assert not d.state().parking
    res = [(t, r) for t, n, r in d.press_log if n == "parkingbrake"]
    assert [r for _, r in res] == ["busy", "busy", "ok"]
    assert all(b[0] - a[0] >= 0.5 - 1e-6 for a, b in itertools.pairwise(res))  # spaced retries
    # a press while a pulse is held is refused by the fake plugin too, and retried by the driver
    world.inputs.held["parkingbrake"] = world.t + 0.3
    d.set_parking(True)
    assert d.state().parking and world.inputs.refused


def test_reverse_to_drive_steps_through_neutral_with_updown(world):
    d = updown_driver(world)
    d.arm()
    d.drive(-1, 1.0)
    assert d.state().gear == -1
    gears = []
    d.watch(lambda r: gears.append(r["truck.displayed.gear"]))
    s, st = d.drive(1, 1.0)
    assert st.gear == 1 and s >= 1.0
    seen = [g for i, g in enumerate(gears) if i == 0 or g != gears[i - 1]]
    assert seen[-2:] == [0, 1] and -1 not in seen[1:]  # R -> N -> D, one confirmed step per press
    ups = [t for t, n, r in d.press_log if n == "gearup" and r == "ok"]
    assert len(ups) == 2 and ups[1] - ups[0] >= 0.5 - 1e-6


def test_updown_with_a_dropped_step_still_arrives(world):
    d = updown_driver(world)
    d.arm()
    d.drive(-1, 1.0)
    world.inputs.drop = 1
    _, st = d.drive(1, 1.0)
    assert st.gear == 1 and len([1 for _, n, r in d.press_log if n == "gearup" and r == "ok"]) == 3


def test_no_button_left_held_after_close(world):
    d = world.driver(DriverConfig(geofence=40))
    d.arm()
    assert d.press("parkingbrake") and world.inputs.held_now() == ["parkingbrake"]
    d.close()
    assert world.inputs.held_now() == [] and not world.inputs.armed


def test_rearm_waits_for_release_from_previous_session(world):
    """ATS 2026-11-26: a second `drive` right after the first failed "already armed or releasing"."""
    world.inputs.release_s = 0.3
    d = world.driver()
    d.arm()
    d.close()
    assert world.inputs.status()["state"] == "releasing"
    d2 = world.driver()
    d2.arm()  # waits out the release instead of aborting
    assert world.inputs.armed
    d2.close()
    world.inputs.release_s = 0.0
    d3 = world.driver()
    d3.arm()
    with pytest.raises(Abort):  # someone else holds the arm: fail at once
        world.driver().arm(timeout=5.0)
    d3.close()


def test_dockobs_keeps_calibrated_rig_over_config():
    from pathlib import Path

    import yaml

    from deploy.dock import DockObs
    spec = yaml.safe_load(Path("scenarios/alley_dock_v1_vnl56_virtual_20261126_113924.yaml").read_text())
    assert spec["rig"]["calibrated"] is True
    raw = {**spec, "rig": {**spec["rig"], "calibrated": False}}
    cal = DockObs(spec, {})
    assert abs(cal.rig_obs["L1"] - 5.633) < 1e-4 and abs(cal.rig_obs["L2"] - 11.065) < 1e-4
    DockObs(raw, {})  # no configs: falls back to the spec without error
