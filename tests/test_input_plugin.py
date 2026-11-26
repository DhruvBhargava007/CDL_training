import contextlib
import itertools
import json
import os
import queue
import socket
import subprocess
import threading
import time
from pathlib import Path

import pytest

from deploy.input_client import InputClient, InputError, main

B = Path(__file__).resolve().parents[1] / "plugin/input/build"
LIB = next((p for p in (B / "cdl_input.dylib", B / "cdl_input.so") if p.exists()), None)
pytestmark = pytest.mark.skipif(LIB is None, reason="input plugin not built")
SEM, GEN = 2, 1


class Host:
    def __init__(self, *args):
        # A private port: these tests must never arm a plugin in a running game.
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        env = {**os.environ, "CDL_INPUT_PORT": str(self.port)}
        self.p = subprocess.Popen(
            [B / "fake_input_host", LIB, *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env
        )
        self.q = queue.Queue()
        self.ready = json.loads(self.p.stdout.readline())["ready"]
        threading.Thread(target=self._pump, daemon=True).start()
        time.sleep(0.1)

    def _pump(self):
        for line in self.p.stdout:
            self.q.put(json.loads(line))

    def client(self):
        return InputClient(port=self.port)

    def key(self, k):
        self.p.stdin.write(k.encode())
        self.p.stdin.flush()

    def events(self, seconds=0.0, feed=None):
        """Events seen so far plus those during the next `seconds`, calling feed() at 100 Hz."""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if feed:
                feed()
            time.sleep(0.01)
        out = []
        while not self.q.empty():
            out.append(self.q.get())
        return out

    def vals(self, seconds=0.0, feed=None):
        return [e["v"] for e in self.events(seconds, feed) if "v" in e]


def wait_for(cond, timeout=5.0):
    end = time.monotonic() + timeout
    while not cond():
        assert time.monotonic() < end, "condition not reached"
        time.sleep(0.02)


@pytest.fixture
def host():
    h = Host()
    yield h
    h.p.kill()
    h.p.wait()


def test_silent_until_armed(host):
    assert host.ready == 2
    with host.client() as c:
        for m in ({"cmd": "constant", "value": 0.5}, {"human": 1, "expert": 1, "lam": 1}, {"cmd": "ping"}):
            c.send(**m)
            assert c.recv()["t"] == "error"
        assert c.status()["state"] == "disarmed"
        assert host.events(0.3) == []


def test_live_blend_and_clamp(host):
    with host.client() as c:
        c.arm()
        v = host.vals(0.8, lambda: c.live(0.2, -0.6, 0.25))
        assert v[-1] == pytest.approx(0.25 * -0.6 + 0.75 * 0.2)
        assert host.vals(1.0, lambda: c.live(5.0, 9.0, 3.0))[-1] == 1.0
        assert host.vals(1.0, lambda: c.live(-5.0, -9.0, -3.0))[-1] == -1.0


@pytest.mark.parametrize("route,dev", [("semantical", SEM), ("generic", GEN)])
def test_route_and_invert(host, route, dev):
    with host.client() as c:
        c.arm(route, invert=True)
        c.constant(0.3)
        ev = host.events(0.8, c.ping)
        assert {e["dev"] for e in ev} == {dev}
        assert ev[-1]["v"] == pytest.approx(-0.3)


def test_refused_semantical_still_allows_generic():
    h = Host("nosem")
    try:
        with h.client() as c:
            assert h.ready == 1
            with pytest.raises(InputError, match="refused"):
                c.arm("semantical")
            c.arm("generic")
    finally:
        h.p.kill()
        h.p.wait()


def test_sine_and_scripted_blend(host):
    with host.client() as c:
        c.arm()
        c.sine(0.4, 1.0)
        v = host.vals(2.0, c.ping)
        assert max(v) == pytest.approx(0.4, abs=0.02) and min(v) == pytest.approx(-0.4, abs=0.02)
        c.blend(human=0.2, amp=0.4, hz=1.0)
        host.vals(0.6, c.ping)
        v = host.vals(1.5, c.ping)
        assert max(v) == pytest.approx(0.3, abs=0.02) and min(v) == pytest.approx(-0.1, abs=0.02)


def test_slew_limit(host):
    with host.client() as c:
        c.arm(slew=0.5)
        ev = host.events(1.0, lambda: c.live(1.0, 1.0, 1.0))
        for a, b in itertools.pairwise(ev):
            assert b["v"] - a["v"] <= 0.5 * (b["t"] - a["t"]) + 2e-3
        assert 0.3 < ev[-1]["v"] < 0.6


def check_release(ev, start):
    """Monotone fade from `start` to exactly 0, then silence."""
    v = [e["v"] for e in ev]
    assert max(v) == pytest.approx(start, abs=0.08)  # fade may already have begun
    assert v[-1] == 0.0
    assert all(b <= a + 1e-6 for a, b in itertools.pairwise(v))
    assert max(a - b for a, b in itertools.pairwise(v)) < 0.4  # faded, not cut


def test_watchdog_stale(host):
    with host.client() as c:
        c.arm()
        host.events(0.8, lambda: c.live(0.0, 0.6, 1.0))
        t = time.monotonic()
        ev = host.events(1.0)
        check_release(ev, 0.6)
        held = [e for e in ev if e["v"] > 0.59]
        assert len(held) / 60 < 0.35  # fade starts ~200 ms after the last command
        assert len(ev) / 60 < 0.8 and time.monotonic() - t >= 1.0
        assert host.events(0.3, lambda: c.live(1, 1, 1)) == []  # latched
        c.drain()
        assert c.status()["state"] == "disarmed"
        c.arm()


def test_watchdog_short_gap_recovers(host):
    with host.client() as c:
        c.arm()
        host.events(0.8, lambda: c.live(0.0, 0.6, 1.0))
        host.events(0.3)
        assert host.vals(0.8, lambda: c.live(0.0, 0.6, 1.0))[-1] == pytest.approx(0.6)


def test_expert_stale_returns_to_human(host):
    with host.client() as c:
        c.arm()
        host.events(0.8, lambda: c.live(0.1, 0.7, 1.0))
        v = host.vals(0.8, lambda: c.send(human=0.1))
        assert v[-1] == pytest.approx(0.1)
        assert c.status()["state"] == "armed"


def test_human_stale_releases_even_with_fresh_expert(host):
    with host.client() as c:
        c.arm()
        host.events(0.8, lambda: c.live(0.0, 0.7, 1.0))
        check_release(host.events(1.0, lambda: c.send(expert=0.7, lam=1.0)), 0.7)


def test_disconnect_releases_and_latches(host):
    c = host.client()
    c.arm()
    c.constant(0.5)
    host.events(0.8, c.ping)
    c.close()
    check_release(host.events(0.8), 0.5)
    with host.client() as d:
        assert d.status()["state"] == "disarmed"
        assert host.events(0.3) == []


def test_second_client_can_only_stop(host):
    with host.client() as c, host.client() as d:
        c.arm()
        c.constant(0.5)
        host.events(0.8, c.ping)
        with pytest.raises(InputError):
            d.arm()
        d.constant(-1)
        assert host.vals(0.2, c.ping)[-1] == pytest.approx(0.5)
        d.drain()
        d.disarm()
        check_release(host.events(0.8, c.ping), 0.5)


BAD = [
    b'{"human":NaN,"expert":0,"lam":0}', b'{"human":0,"expert":Infinity,"lam":0}', b'{"human":1e999,"expert":0,"lam":0}',
    b'{"human":0,"expert":-nan,"lam":0}', b'{"human":"1","expert":0,"lam":0}', b'{"human":null,"expert":0,"lam":0}',
    b'{"human":1,"expert":1}', b'{"human":1,"human":1,"expert":1,"lam":1}', b'{"human":1,"expert":1,"lam":1,"x":1}',
    b'{"human":1,"expert":1,"lam":1}}', b'{"human":[1],"expert":1,"lam":1}', b"{}", b"[]", b"", b"garbage",
    b"\x00\xff\xfe", b'{"cmd":', b'{"cmd":"arm","slew":-1}', b'{"cmd":"sine","hz":1e9}', b'{"cmd":"constant"}',
    b'{"cmd":"constant","value":true}', b'{"cmd":5}', b'{"cmd":"nope"}', b'{"human":01,"expert":0,"lam":0}',
]  # fmt: skip


def test_malformed_is_rejected_and_does_not_feed_watchdog(host):
    with host.client() as c:
        for b in BAD:
            c.sock.sendall(b + b"\n")
            assert c.recv()["t"] == "error", b
        c.arm()
        host.events(0.8, lambda: c.live(0.0, 0.5, 1.0))
        i = iter(BAD * 20)
        check_release(host.events(1.0, lambda: c.sock.sendall(next(i) + b"\n")), 0.5)
    assert host.p.poll() is None


def test_oversized_line_drops_client_and_releases(host):
    with host.client() as c:
        c.arm()
        host.events(0.8, lambda: c.live(0.0, 0.5, 1.0))
        c.sock.sendall(b"x" * 10000)
        check_release(host.events(0.8), 0.5)
    with host.client() as d:
        assert d.status()["state"] == "disarmed"


def test_disarm_while_idle_does_not_block_next_arm(host):
    with host.client() as c:
        c.disarm()
        c.arm()
        c.disarm()
        time.sleep(0.6)
        c.arm()
        assert host.vals(0.8, lambda: c.live(0.4, 0.0, 0.0))[-1] == pytest.approx(0.4)


def test_split_packets(host):
    with host.client() as c:
        c.arm()

        def feed():
            c.sock.sendall(b'{"human":0.3,"exp')
            c.sock.sendall(b'ert":0,"lam":0}\n')

        assert host.vals(0.8, feed)[-1] == pytest.approx(0.3)


def test_device_deactivation_sends_neutral_on_return(host):
    with host.client() as c:
        c.arm()
        c.constant(0.5)
        host.events(0.8, c.ping)
        host.key("i")
        host.events(0.3, c.ping)
        c.drain()  # stale "not armed" replies to the pings
        wait_for(lambda: not c.status()["semantical"]["polled"])  # observable, not a fixed sleep
        with pytest.raises(InputError, match="not polling"):
            c.arm()
        host.key("a")
        assert host.vals(0.5) == [0.0]


def test_reinit_is_fast_and_disarms(host):
    with host.client() as c:
        c.arm()
        c.constant(0.5)
        host.events(0.5, c.ping)
        host.key("r")
        ev = host.events(0.5)
        assert next(e["reinit_ms"] for e in ev if "reinit_ms" in e) < 300
        with pytest.raises((ConnectionError, OSError)):
            while c.recv(0.2):
                pass
    with host.client() as d:
        assert d.status()["state"] == "disarmed"
        host.events()
        assert host.events(0.2) == []


def test_callback_stays_fast_under_flood(host):
    with host.client() as c, host.client() as idle:
        c.arm()
        idle.subscribe()  # never reads
        blob = b'{"human":0.1,"expert":0.1,"lam":0.5}\n' * 200
        host.events(1.5, lambda: c.sock.sendall(blob))
        host.key("p")
        ev = host.events(0.2)
        # Generous: the host thread can be descheduled. A blocked callback would take >= 20 ms.
        assert next(e["worst_ms"] for e in ev if "worst_ms" in e) < 15


def test_clean_exit_while_armed(host):
    with host.client() as c:
        c.arm()
        c.constant(0.5)
        host.key("q")
        assert host.p.wait(2) == 0


def test_cli(host, monkeypatch, tmp_path):
    monkeypatch.setenv("CDL_INPUT_PORT", str(host.port))
    log = tmp_path / "o.jsonl"
    for cmd, peak in (("constant", 0.2), ("sine", 0.2), ("blend", 0.1), ("step", 0.2), ("arm", 0.0)):
        # 1.5 s at 1 Hz: the peak at 1.25 s comes after the 0.3 s fade-in (the one at 0.25 s does not)
        extra = ["--hz", "1"] if cmd in ("sine", "blend") else []
        secs = "1.5" if extra else "1"
        assert main([cmd, "--seconds", secs, "--log", str(log), *extra]) == 0
        v = host.vals(0.6)
        assert max(v) == pytest.approx(peak, abs=0.02), cmd
        assert v[-1] == 0.0
        assert json.loads(log.read_text().splitlines()[0])["wall_us"] > 0
    assert main(["status"]) == 0 and main(["disarm"]) == 0
    host.p.kill()
    host.p.wait()
    assert main(["status"]) == 1


# ---- v2: pedals, buttons, fail-safe parking --------------------------------
def by(ev, name):
    return [e for e in ev if e.get("n") == name]


def test_v2_registers_all_inputs(host):
    with host.client() as c:
        st = c.status()
    assert st["inputs"] == 21 and st["telemetry"]["ok"] and st["park"] == "idle" and st["version"] == "0.2.2"


def test_pedals_only_session_leaves_steering_alone(host):
    with host.client() as c:
        c.arm(steer=False, max_pedal=0.3)
        assert host.events(0.3, c.ping) == []  # armed but nothing claimed: silent
        ev = host.events(1.0, lambda: c.live(aforward=0.9))
        assert {e["n"] for e in ev} == {"aforward"}
        v = [e["v"] for e in ev]
        assert v[-1] == pytest.approx(0.3, abs=1e-6)  # capped in the plugin
        assert all(b - a <= 1.0 * (y["t"] - x["t"]) + 2e-3 for (a, x), (b, y) in
                   itertools.pairwise(zip(v, ev)))  # rate-limited rise
        with pytest.raises(InputError, match="not claimed"):
            c.send(human=0.1)
            c._ask("never", cmd="ping")
        c.drain()
        ev = host.events(0.9)  # client goes quiet: release once, then silence, session over
        assert by(ev, "steering") == []
        # a watchdog end after driving the pedals parks; the fake truck is standing still
        assert [e["v"] for e in by(ev, "parkingbrake")] == [1.0, 0.0]
        ev = by(ev, "aforward")
        assert [e["v"] for e in ev][-1] == 0.0 and [e["v"] for e in ev].count(0.0) == 1
        assert c.status()["state"] == "disarmed"


def test_pedal_release_and_stale_per_axis(host):
    with host.client() as c:
        c.arm(steer=False)
        host.events(0.5, lambda: c.live(aforward=0.2, abackward=0.1))
        c.release("aforward")
        ev = host.events(0.4, lambda: c.live(abackward=0.1))
        v = [e["v"] for e in by(ev, "aforward")]
        assert v[-1] == 0.0 and v.count(0.0) == 1
        assert by(ev, "abackward")[-1]["v"] == pytest.approx(0.1)
        ev = host.events(0.5, c.ping)  # abackward no longer sent: its own watchdog releases it
        v = [e["v"] for e in by(ev, "abackward")]
        assert v[-1] == 0.0 and v.count(0.0) == 1
        assert c.status()["state"] == "armed"


def test_button_pulse(host):
    with host.client() as c:
        with pytest.raises(InputError, match="armed"):
            c.press("quicksave")
        c.arm(steer=False, pulse_ms=150)
        with pytest.raises(InputError, match="unknown button"):
            c.press("horn")
        c.press("quicksave")
        ev = by(host.events(0.5, c.ping), "quicksave")
        assert [e["v"] for e in ev] == [1.0, 0.0] and all(e["b"] for e in ev)
        assert 0.13 < ev[1]["t"] - ev[0]["t"] < 0.25
        c.press("gearreverse", ms=20)  # shorter than a frame: still one frame down
        ev = by(host.events(0.3, c.ping), "gearreverse")
        assert [e["v"] for e in ev] == [1.0, 0.0] and ev[1]["t"] > ev[0]["t"]


def test_button_repeat_mode_and_disarm_releases(host):
    with host.client() as c:
        c.arm(repeat=True)
        c.press("j_down", ms=1000)
        ev = host.events(0.4, lambda: c.live(0.0, 0.0, 0.0, aforward=0.1))
        assert len(by(ev, "j_down")) > 10 and all(e["v"] == 1.0 for e in by(ev, "j_down"))
        c.drain()
        c.disarm()
        ev = host.events(0.8)
        jd = [e["v"] for e in by(ev, "j_down")]  # a repeat 1 sent just before the disarm may still be in flight
        assert jd[-1] == 0.0 and jd.count(0.0) == 1 and set(jd[:-1]) <= {1.0}
        af = [e["v"] for e in by(ev, "aforward")]
        assert af[-1] == 0.0 and af.count(0.0) == 1
        assert by(ev, "steering")[-1]["v"] == 0.0
        assert host.events(0.3) == []
        assert c.status()["park"] == "idle"  # a deliberate disarm does not park


def test_generic_route_has_no_pedals(host):
    with host.client() as c:
        with pytest.raises(InputError, match="only steers"):
            c.arm("generic", steer=False)
        c.arm("generic")
        c.live(0.1, aforward=0.2)
        assert "semantical" in c.recv()["error"]
        with pytest.raises(InputError, match="semantical"):
            c.press("quickload")


def test_steering_stale_releases_pedals_at_once(host):
    with host.client() as c:
        c.arm()
        host.events(0.6, lambda: c.live(0.4, aforward=0.2))
        ev = host.events(0.3, lambda: c.live(aforward=0.2))  # steering stops, pedals keep coming
        ped = [e["v"] for e in by(ev, "aforward")]
        assert ped[-1] == 0.0 and ped.count(0.0) == 1
        assert by(ev, "steering")[-1]["v"] < 0.4  # steering fades rather than cuts


def test_lost_client_parks_at_standstill(host):
    host.key("m")
    c = host.client()
    c.arm(steer=False)
    host.events(0.5, lambda: c.live(aforward=0.2))
    c.close()
    ev = host.events(1.0)
    # Frames sent before close() may still be in the host's pipe: a run of 0.2, then exactly one release.
    af = [e["v"] for e in by(ev, "aforward")]
    assert af[-1] == 0.0 and af.count(0.0) == 1 and all(abs(x - 0.2) < 1e-6 for x in af[:-1])
    assert by(ev, "parkingbrake") == []  # still moving
    with host.client() as d:
        assert d.status()["park"] == "waiting"
        host.key("s")
        ev = host.events(1.0)
        assert [e["v"] for e in by(ev, "parkingbrake")] == [1.0, 0.0]
        assert d.status()["park"] == "engaged" and d.status()["telemetry"]["parking"]
        d.park()  # already on: never toggled off
        assert by(host.events(0.8), "parkingbrake") == [] and d.status()["park"] == "engaged"


def test_stale_steer_session_with_pedals_parks(host):
    with host.client() as c:
        c.arm()
        host.events(0.5, lambda: c.live(0.0, aforward=0.1))
        ev = host.events(1.5)  # client hangs but stays connected
        assert [e["v"] for e in by(ev, "parkingbrake")] == [1.0, 0.0]


def test_park_needs_telemetry_and_arm_cancels(host):
    with host.client() as c:
        host.key("m")
        c.park()
        time.sleep(0.1)
        assert c.status()["park"] == "waiting"
        c.arm(steer=False)
        time.sleep(0.1)
        assert c.status()["park"] == "cancelled"
        c.disarm()
        host.key("x")
        time.sleep(0.7)
        c.park()
        time.sleep(0.1)
        assert c.status()["park"] == "no_telemetry"
        assert by(host.events(0.3), "parkingbrake") == []


def test_pause_event_and_deactivation_release_everything(host):
    with host.client() as c:
        c.arm(steer=False)
        host.events(0.4, lambda: c.live(aforward=0.2))
        host.key("P")
        ev = host.events(0.3, lambda: c.live(aforward=0.2))
        assert [e["v"] for e in by(ev, "aforward")][-1] == 0.0
        time.sleep(0.1)
        c.drain()  # "not armed" replies to the live messages sent after the pause
        assert c.status()["state"] == "disarmed"
        host.key("U")
        c.arm(steer=False)
        host.events(0.4, lambda: c.live(abackward=0.2))
        host.key("i")
        host.events(0.3)
        host.key("a")
        assert [e["v"] for e in by(host.events(0.3), "abackward")] == [0.0]


def test_steering_only_fallback():
    h = Host("nomulti")
    try:
        with h.client() as c:
            assert c.status()["inputs"] == 1
            c.arm()
            assert h.vals(0.6, lambda: c.live(0.3, 0.0, 0.0))[-1] == pytest.approx(0.3)
            c.live(0.3, aforward=0.1)
            assert "semantical" in c.recv()["error"]
            with pytest.raises(InputError, match="not registered"):
                c.park()
    finally:
        h.p.kill()
        h.p.wait()


def test_cli_pedal_and_press(host, monkeypatch):
    monkeypatch.setenv("CDL_INPUT_PORT", str(host.port))
    assert main(["pedal", "--aforward", "0.1", "--seconds", "0.5"]) == 0
    ev = host.events(0.5)
    assert max(e["v"] for e in by(ev, "aforward")) == pytest.approx(0.1) and by(ev, "aforward")[-1]["v"] == 0
    assert main(["press", "quickload"]) == 0
    assert [e["v"] for e in by(host.events(0.3), "quickload")] == [1.0, 0.0]
    assert main(["park"]) == 0


# ---- 0.2.2: releases are never lost; presses queue -------------------------
def game_state(ev):
    """What the game holds per (device, input): the last value it was given."""
    out = {}
    for e in ev:
        if "v" in e:
            out[(e["dev"], e["n"])] = e["v"]
    return out


def edges(ev, name, collapse=False):
    """(down_t, up_t) per pulse of one input, checking it strictly alternates 1, 0. collapse: a repeated value (a
    release re-sent after a pause) is not a new edge."""
    v = [(e["v"], e["t"]) for e in by(ev, name)]
    if collapse:
        v = [x for k, x in enumerate(v) if k == 0 or x[0] != v[k - 1][0]]
    assert [x for x, _ in v] == [1.0, 0.0] * (len(v) // 2), v
    return [(v[k][1], v[k + 1][1]) for k in range(0, len(v), 2)]


def assert_all_released(c, ev):
    assert all(v == 0 for v in game_state(ev).values()), game_state(ev)
    st = c.status()
    assert st["all_released"] and st["pending_release"] == [] and st["held"] == []
    assert st["buttons_down"] == []
    assert all(v == 0 for d in st["seen_milli"].values() for v in d.values())


def test_status_reports_seen_and_pending(host):
    with host.client() as c:
        st = c.status()
        assert st["all_released"] and set(st["seen_milli"]) == {"semantical", "generic"}
        assert len(st["seen_milli"]["semantical"]) == 21
        assert st["press_queue"] == {} and st["press_dropped"] == 0
        c.arm(steer=False)
        c.press("gearup", ms=1000)
        host.events(0.2, c.ping)
        st = c.status()
        assert st["seen_milli"]["semantical"]["gearup"] == 1000 and st["held"] == ["gearup"]
        assert not st["all_released"] and st["pending_release"] == []
        host.key("i")
        time.sleep(0.1)
        st = c.status()
        assert st["held"] == [] and st["pending_release"] == ["gearup"] and not st["all_released"]


def test_press_then_deactivate_releases_on_reactivation(host):
    with host.client() as c:
        c.arm(steer=False)
        c.press("gearup", ms=1000)
        ev = host.events(0.2, c.ping)
        host.key("i")
        ev += host.events(0.5)
        assert [e["v"] for e in by(ev, "gearup")] == [1.0]  # held in the game while the device is inactive
        host.key("a")
        ev += host.events(0.3)
        assert [e["v"] for e in by(ev, "gearup")] == [1.0, 0.0]
        c.drain()
        assert_all_released(c, ev)
        host.key("i")  # inactive again while idle: nothing new to release
        host.events(0.1)
        host.key("a")
        assert host.events(0.3) == []


@pytest.mark.parametrize("how", ["disarm", "watchdog", "disconnect"])
def test_press_then_session_end_releases(host, how):
    c = host.client()
    c.arm(steer=False)
    c.press("gearup", ms=1500)
    ev = host.events(0.2, c.ping)
    if how == "disarm":
        c.disarm()
    elif how == "disconnect":
        c.close()
    ev += host.events(0.6)  # watchdog: no pings for 200 ms
    assert [e["v"] for e in by(ev, "gearup")] == [1.0, 0.0]
    assert ev[-1]["n"] == "gearup" or by(ev, "parkingbrake")  # nothing else, bar a parking pulse
    with host.client() as d:
        assert_all_released(d, ev)
    c.close()


def test_release_during_pause_is_resent_after(host):
    with host.client() as c:
        c.arm(steer=False)
        c.press("gearup", ms=1000)
        host.events(0.2, c.ping)
        # The device stays polled while paused: the 0 goes out but may not reach the gameplay mix.
        host.key("P")
        ev = host.events(0.4)
        assert [e["v"] for e in by(ev, "gearup")] == [0.0]
        assert c.status()["pending_release"] == ["gearup"]
        host.key("U")
        ev = host.events(0.3)
        assert [e["v"] for e in by(ev, "gearup")] == [0.0]  # re-sent once, after the pause
        assert c.status()["all_released"] and host.events(0.3) == []


def test_reinit_while_pressed_releases(host):
    with host.client() as c:
        c.arm(steer=False)
        c.press("gearup", ms=1500)
        ev = host.events(0.2, c.ping)
        host.key("r")
        ev += host.events(0.4)
    assert [e["v"] for e in by(ev, "gearup")] == [1.0, 0.0]


def test_two_quick_presses_make_two_edges(host):
    with host.client() as c:
        c.arm(steer=False, pulse_ms=60)
        c.press("gearup")
        c.send(cmd="press", input="gearup")  # no wait: lands while the first pulse is down
        c.send(cmd="press", input="gearup")
        replies = [c.recv() for _ in range(2)]
        assert [r["t"] for r in replies] == ["pressed", "pressed"] and replies[1]["ahead"] >= 1
        ev = host.events(1.0, c.ping)
        e = edges(ev, "gearup")
        assert len(e) == 3
        for (d0, u0), (d1, _) in itertools.pairwise(e):
            assert u0 > d0 and d1 > u0 and d1 - u0 > 0.025  # >= 2 frames up between pulses
        assert all(u - d > 0.025 for d, u in e)  # >= 2 frames down, though 60 ms was asked
        assert c.status()["press_queue"] == {}


def test_press_queue_is_bounded(host):
    with host.client() as c:
        c.arm(steer=False, pulse_ms=500)
        for _ in range(6):
            c.send(cmd="press", input="gearup")
        r = [c.recv() for _ in range(6)]
        assert [x["t"] for x in r].count("pressed") >= 4
        busy = [x for x in r if x["t"] == "error"]
        assert busy and all("busy" in x["error"] and "retry" in x["error"] for x in busy)
        ev = host.events(0.1, c.ping)  # the first pulse is down
        c.disarm()
        ev += host.events(0.4)
        assert [e["v"] for e in by(ev, "gearup")] == [1.0, 0.0]
        st = c.status()
        assert st["press_dropped"] >= 3 and st["press_queue"] == {} and st["all_released"]


def test_press_after_session_end_is_refused(host):
    with host.client() as c:
        c.arm(steer=False)
        host.events(0.4)  # watchdog ends the session
        with pytest.raises(InputError, match="armed"):
            c.press("gearup")


OPS = ["arm", "arm", *["press"] * 6, "live", "disarm", "toggle", "pause", "drop", "quiet",
       "oversize"]  # fmt: skip


@pytest.mark.parametrize("seed", range(6))
def test_random_sequences_never_leave_inputs_held(host, seed):
    """Random commands, device (de)activation, pauses and lost clients: the game is never left holding a value."""
    import random

    rng = random.Random(seed)
    names = ["gearup", "geardown", "quickload", "parkingbrake"]
    ev = []
    c = host.client()
    active, paused, armed, steer = True, False, False, False
    for _ in range(80):
        op = rng.choice(OPS)
        try:
            if op == "arm":
                c.drain()
                steer = rng.random() < 0.5
                c.arm(steer=steer, pulse_ms=rng.choice([20, 60, 120]))
                armed = True
            elif op == "press" and armed:
                c.send(cmd="press", input=rng.choice(names), ms=rng.choice([20, 50, 150, 400]))
            elif op == "live" and armed:
                c.send(**({"human": rng.uniform(-0.5, 0.5)} if steer else {}), aforward=rng.uniform(0, 0.3))
            elif op == "disarm":
                c.send(cmd="disarm")
                armed = False
            elif op == "toggle":
                active = not active
                host.key("a" if active else "i")
            elif op == "pause":
                paused = not paused
                host.key("P" if paused else "U")
            elif op in ("drop", "oversize"):
                if op == "oversize":
                    c.sock.sendall(b"x" * 5000)  # the plugin drops the client
                    time.sleep(0.05)
                c.close()
                c = host.client()
                armed = False
        except (InputError, OSError):
            armed = False

        def keep(c=c, steer=steer):
            c.send(**({"human": 0.1} if steer else {"cmd": "ping"}))

        wait = 0.3 if op == "quiet" else rng.choice([0.0, 0.02, 0.05, 0.1])
        ev += host.events(wait, keep if armed and op != "quiet" else None)
    host.key("a")
    host.key("U")
    with contextlib.suppress(InputError, OSError):
        c.send(cmd="disarm")
    ev += host.events(1.5)  # every steering fade and pulse has ended
    c.close()
    with host.client() as d:
        if d.status()["park"] == "waiting":  # a fail-safe park is legitimate; let it finish
            ev += host.events(1.0)
        ev += host.events(0.3)
        assert_all_released(d, ev)
    pulses = [p for n in names for p in edges(ev, n, collapse=True)]  # every pulse is a clean down/up pair
    assert all(up > down for down, up in pulses)
