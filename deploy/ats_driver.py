"""Telemetry + input in one loop: a speed controller, gear changes at standstill, steering, safety, latency.

    python -m deploy.ats_driver status                       plugin and truck state (read-only)
    python -m deploy.ats_driver stop                         emergency: release all, brake, parking brake
    python -m deploy.ats_driver steer --value 0.2 --seconds 3          parked; steering only
    python -m deploy.ats_driver creep --direction forward --throttle 0.1 --seconds 2 --yard-confirmed
    python -m deploy.ats_driver drive --direction reverse --distance 2 --yard-confirmed
    python -m deploy.ats_driver save | load                  quicksave / quickload, verified by telemetry
    python -m deploy.ats_driver latency                      parked; command -> input/effective steering

Pedals: aforward = throttle, abackward = brake (ATS transmission "automatic", NOT arcade, where the brake key
also reverses). --reverse-swap swaps them while in reverse, if the game turns out to do that. Gear is changed only
at a standstill with gearreverse / geardrive pulses and confirmed from truck.displayed.gear. The parking brake is a
toggle, so it is only pressed after telemetry shows its state.

Safety (every tick): telemetry stale or closed, game paused, plugin disarmed (pause, menu, `stop` from another
terminal), speed above the cap, hitch above the cap, or the truck outside the geofence all raise Abort. The caller
then runs emergency(): brake to a standstill and set the parking brake (or, if the plugin is no longer ours, ask
the plugin's own fail-safe to park). Ctrl-C does the same.
ASSUMPTIONS to check in game: pedal scaling, brake strength, idle creep, and whether a held abackward at a
standstill stays a brake.
"""
import argparse
import contextlib
import json
import math
import statistics
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field, replace

from ats_bridge import ports
from ats_bridge.geometry import local_to_world, rig_params, wrap
from ats_bridge.recorder import attempt_meta, flatten, write

from .input_client import InputClient, InputError
from .share import Publisher


class Abort(RuntimeError):
    def __init__(self, reason, external=False):
        super().__init__(reason)
        self.reason, self.external = reason, external


# ---- telemetry -------------------------------------------------------------
class Telemetry:
    """Latest frame plus an optional log of every frame. feed() may be called directly (tests) or by start()."""

    def __init__(self, messages=None, clock=time.monotonic):
        self._src, self.clock = messages, clock
        self.cv = threading.Condition()
        self.hello, self.configs, self.events = {}, {}, deque(maxlen=2000)
        self.row, self.seq, self.closed = None, 0, False
        self.logging, self._log = False, []

    def start(self):
        threading.Thread(target=self._run, daemon=True).start()
        return self

    def _run(self):
        if self._src is None:
            from ats_bridge.client import stream
            self._src = stream()
        try:
            for m in self._src:
                self.feed(m)
        finally:
            with self.cv:
                self.closed = True
                self.cv.notify_all()

    def feed(self, m):
        t = m.get("t")
        with self.cv:
            if t == "hello":
                self.hello = m
            elif t == "config":
                self.configs[m["id"]] = m["attrs"]
                self.events.append(m)
            elif t == "frame":
                row = flatten(m)
                row["mono"] = self.clock()
                self.row = row
                self.seq += 1
                if self.logging:
                    self._log.append(row)
                self.cv.notify_all()
            else:
                self.events.append(m)

    def take(self):
        """Rows logged since the last call."""
        with self.cv:
            out, self._log = self._log, []
        return out

    def wait(self, after_seq, timeout):
        with self.cv:
            self.cv.wait_for(lambda: self.seq > after_seq or self.closed, timeout)
            return self.seq > after_seq


@dataclass
class TruckState:
    mono: float
    x: float  # tractor rear-axle centre, world
    z: float
    yaw: float
    trailer_yaw: float | None
    hitch: float | None
    v: float  # signed, reverse < 0
    gear: int  # sign of the selected gear (truck.displayed.gear)
    parking: bool
    paused: bool
    steer_in: float | None
    steer_eff: float | None
    row: dict = field(repr=False)


def truck_state(row, configs):
    p = row.get
    q = [p(f"truck.world.placement.{k}") for k in ("x", "z", "yaw")]
    if None in q:
        return None
    try:
        rear = rig_params(configs)["tractor_rear_z"]
    except (KeyError, ValueError):
        rear = None
    if rear is None and configs.get("truck"):
        rear = 0.0  # ASSUMPTION: no trailer config; use the model origin
    x, z = local_to_world(q[0], q[1], q[2], 0.0, rear or 0.0)
    ty = p("trailer.world.placement.yaw") if p("trailer.connected") else None
    # The selector (D / N / R) is truck.displayed.gear; truck.engine.gear stays 0 at a standstill with the
    # parking brake on (measured 2026-11-25), so it cannot confirm a shift.
    g = p("truck.displayed.gear")
    g = (p("truck.engine.gear") if g is None else g) or 0
    return TruckState(p("mono", 0.0), x, z, q[2], ty, None if ty is None else wrap(ty - q[2]),
                      p("truck.speed") or 0.0, (g > 0) - (g < 0), bool(p("truck.brake.parking")),
                      bool(p("paused")), p("truck.input.steering"), p("truck.effective.steering"), row)


# ---- driver ----------------------------------------------------------------
@dataclass(frozen=True)
class DriverConfig:
    creep: float = 1.0  # m/s target magnitude
    speed_cap: float = 2.0  # m/s: abort above cap + margin
    cap_margin: float = 0.3
    hitch_cap: float = math.radians(50)
    geofence: float | None = None  # m from the anchor (rear axle at arm time unless set)
    max_pedal: float = 0.5  # also enforced in the plugin
    ff: float = 0.08  # throttle feed-forward while moving
    kp: float = 0.25  # throttle per m/s of speed error
    ki: float = 0.15
    kb: float = 0.6  # brake per m/s of overspeed
    stop_brake: float = 0.5  # brake while stopping
    hold_brake: float = 0.25  # brake held at a standstill
    still: float = 0.05  # m/s counts as standstill
    still_hold: float = 0.3  # s at standstill before shifting or parking
    shift_timeout: float = 2.0  # s per gear press before retrying
    shift_tries: int = 5
    stale: float = 1.5  # s without telemetry; ATS on this Mac stalls >0.5 s at times (2026-11-25), and the sim is frozen then too
    rate: float = 60.0  # Hz
    reverse_swap: bool = False
    invert: bool = False  # flip the steering sign sent to the game (if test 2 of deploy/README.md says so)
    # Measured in ATS 1.62 (2026-11-25): the semantical `steering` mix is a RATE command like keyboard steering.
    # |u| sets how fast effective steering moves (about 0.625/s at |u| = 1, data/calibration/vnl56_dry53f_fit.json
    # steer_rate_p99 / max_steer), 0 holds, and +u steers RIGHT.
    # "rate" closes the loop on truck.effective.steering so callers still pass a target position.
    # Real automatic (measured 2026-11-25): geardrive/gearreverse do nothing; the selector moves one step per
    # gearup / geardown press (keyboard Shift / Ctrl), so R <- N -> D. "direct" uses geardrive/gearreverse.
    shift_mode: str = "updown"
    steer_mode: str = "rate"  # "rate" or "position" (fake ATS / an analog axis)
    steer_gain: float = 4.0  # rate command per unit of position error
    steer_sign: float = -1.0  # sent sign for a leftward (positive) correction
    steer_deadband: float = 0.005
    # Buttons (measured in ATS 2026-11-25): a press during a pulse is refused "busy", and a press can be accepted by
    # the plugin yet not register in the game. So every press is spaced >= press_spacing from the previous attempt
    # (accepted or refused), a refused press is retried (never counted as done), and gear / parking-brake changes
    # are only taken as done when telemetry (truck.displayed.gear, truck.brake.parking) shows them.
    press_spacing: float = 0.5  # s between press attempts; > the plugin pulse (120 ms)
    park_confirm: float = 1.5  # s to wait for truck.brake.parking after an accepted toggle before re-pressing


class Driver:
    """One owner of the plugin session. Use as a context manager; exit always releases everything."""

    def __init__(self, inputs, tel, cfg=DriverConfig(), clock=time.monotonic, sleep=time.sleep, show=print,
                 wall_us=lambda: time.time_ns() // 1000):
        """clock / sleep: monotonic seconds; wall_us: the clock telemetry stamps frames with (wall_us)."""
        self.inputs, self.tel, self.cfg, self.clock, self.sleep, self.show = inputs, tel, cfg, clock, sleep, show
        self.wall_us = wall_us
        self.anchor = None
        self.armed = False
        self.suspend = 0  # >0 while a reset is expected: pause / disarm / pose jumps are allowed
        self.integ = 0.0
        self.still_since = None
        self.shift = {"want": 0, "t": None, "tries": 0, "gear": None}
        self.park_t = None
        self.press_t = None  # last press attempt (accepted or refused)
        self.press_log = []  # (time, name, "ok" | "busy" | "spacing")
        self.cmd = {"cmd.steer": 0.0, "cmd.aforward": 0.0, "cmd.abackward": 0.0, "cmd.motion": 0, "cmd.target": 0.0}
        self.next_t = None
        self.rows = []  # annotated log when recording
        self.recording = False
        self.hooks = []  # f(row) for every telemetry row, after the command columns are added
        self.guards = []  # f(state) every tick unless suspended (emergency stop, resets); raise Abort to stop
        self.feed = Publisher(clock=clock)  # display-only UDP feed for deploy.inputs_view; best effort

    # -- session
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def arm(self, timeout=10.0):
        """Arm steering + pedals. Retries while the game is not polling the device (loading, menu)."""
        end = self.clock() + timeout
        while True:
            try:
                self.inputs.drain()
                self.inputs.arm(max_pedal=self.cfg.max_pedal, **({"invert": True} if self.cfg.invert else {}))
                self.armed = True
                return
            except InputError as e:
                # "already armed or releasing": wait out a release from the previous session (it takes a few
                # game frames, longer while the game stalls), but fail at once if another client holds the arm.
                if self.clock() > end or ("already armed" in str(e) and self._plugin_state() != "releasing"):
                    raise Abort(f"cannot arm: {e}") from e
                self.sleep(0.2)

    def _plugin_state(self):
        try:
            return self.inputs.status().get("state")
        except (InputError, OSError, AttributeError):
            return None

    def close(self):
        """End the session. The plugin releases every input (pedals, steering, held buttons) on disarm and on
        disconnect (plugin/input/README.md "All release"), so a button can never stay pressed after this."""
        with contextlib.suppress(Exception):
            if self.armed:
                self.inputs.release("pedals")
        with contextlib.suppress(Exception):
            if self.armed:
                self.inputs.disarm()
        self.armed = False

    @contextlib.contextmanager
    def resetting(self):
        self.suspend += 1
        try:
            yield
        finally:
            self.suspend -= 1

    # -- state and safety
    def state(self):
        r = self.tel.row
        if r is None or self.tel.closed:
            raise Abort("no telemetry (is ATS running with the telemetry plugin?)")
        st = truck_state(r, self.tel.configs)
        if st is None:
            raise Abort("telemetry has no truck pose")
        return st

    def check(self, st):
        c = self.cfg
        if self.suspend:
            return
        if self.clock() - st.mono > c.stale:
            raise Abort("telemetry stale")
        if st.paused:
            raise Abort("game paused", external=True)
        if abs(st.v) > c.speed_cap + c.cap_margin:
            raise Abort(f"overspeed {st.v:.2f} m/s")
        if st.hitch is not None and abs(st.hitch) > c.hitch_cap:
            raise Abort(f"hitch {math.degrees(st.hitch):.0f} deg over cap")
        if c.geofence is not None and self.anchor is not None:
            d = math.dist((st.x, st.z), self.anchor)
            if d > c.geofence:
                raise Abort(f"left the geofence ({d:.1f} m > {c.geofence} m)")
        for g in self.guards:
            g(st)

    def _drain(self):
        for m in self.inputs.drain():
            if m.get("t") != "error":
                continue
            if "not armed" in m["error"]:
                self.armed = False  # pause, menu, loading, focus loss or `stop` from another terminal
                if not self.suspend:
                    raise Abort("plugin disarmed (pause, menu, focus or an external stop)", external=True)
            elif not self.suspend:
                raise Abort(f"plugin error: {m['error']}")

    def set_anchor(self, st=None):
        st = st or self.state()
        self.anchor = (st.x, st.z)

    # -- control
    def _pedals(self, st, motion, target):
        """(aforward, abackward, button to press or None)."""
        c, now = self.cfg, self.clock()
        still = abs(st.v) < c.still
        self.still_since = (self.still_since or now) if still else None
        settled = still and now - self.still_since >= c.still_hold
        stop = (0.0, c.hold_brake if still else c.stop_brake)
        if motion == 0:
            self.integ = 0.0
            return (*stop, None)
        if st.parking:  # release it at a standstill; it is a toggle, so re-press only after park_confirm
            if settled and (self.park_t is None or now - self.park_t > c.park_confirm):
                return (*stop, "parkingbrake")
            return (*stop, None)
        self.park_t = None
        if st.gear != motion:
            self.integ = 0.0
            sh = self.shift
            if sh["want"] != motion:
                sh.update(want=motion, t=None, tries=0, gear=None)
            if sh["t"] is not None and st.gear != sh["gear"]:  # the last press took (e.g. R -> N): next step
                sh.update(t=None, tries=0, gear=None)
            if settled and (sh["t"] is None or now - sh["t"] > c.shift_timeout):
                if sh["tries"] >= c.shift_tries:
                    raise Abort(f"gear {'R' if motion < 0 else 'D'} did not engage")
                if c.shift_mode == "updown":
                    return (*stop, "geardown" if motion < st.gear else "gearup")
                return (*stop, "gearreverse" if motion < 0 else "geardrive")
            return (*stop, None)
        self.shift.update(want=0, t=None, tries=0, gear=None)
        along = st.v * motion  # positive when moving the way we want
        if along < -c.still:  # rolling the wrong way
            self.integ = 0.0
            return (0.0, c.stop_brake, None)
        err = target - along
        dt = 1 / c.rate
        if abs(err) < 0.3:  # conditional integration: no wind-up while accelerating from rest
            self.integ = min(max(self.integ + err * dt, -1.0), 1.0)
        thr = c.ff + c.kp * err + c.ki * self.integ if target > 0 else 0.0
        brk = c.kb * max(-err - 0.15, 0.0)
        return (min(max(thr, 0.0), c.max_pedal) if brk == 0 else 0.0, min(brk, c.max_pedal), None)

    def steer_command(self, target, st):
        """Position target (left-positive, effective-steering units) -> value to send to the game."""
        if self.cfg.steer_mode != "rate":
            return target
        eff = st.steer_eff if st is not None else None
        if eff is None or not math.isfinite(eff):
            return 0.0
        err = target - eff
        if abs(err) < self.cfg.steer_deadband:
            return 0.0
        return min(max(self.cfg.steer_sign * self.cfg.steer_gain * err, -1.0), 1.0)

    def tick(self, steer=0.0, motion=0, speed=None, extra=None):
        """One control period: safety, pedals, gear, steering. motion -1/0/+1; speed defaults to cfg.creep.
        extra: more columns for the log rows of this period (e.g. cmd.expert, cmd.lam)."""
        c = self.cfg
        st = self.state()
        self.check(st)
        target = min(c.creep if speed is None else speed, c.speed_cap)
        fwd, back, button = self._pedals(st, motion, target)
        if c.reverse_swap and st.gear < 0:
            fwd, back = back, fwd
        steer = min(max(float(steer), -1.0), 1.0)
        if not math.isfinite(steer):
            steer = 0.0
        self.cmd = {"cmd.steer": steer, "cmd.aforward": fwd, "cmd.abackward": back, "cmd.motion": motion,
                    "cmd.target": target * motion, **(extra or {})}
        if self.feed is not None:
            self.feed.send(self.cmd, getattr(st, "steer_eff", None))
        if self.armed:
            self.inputs.live(human=self.steer_command(steer, st), aforward=fwd, abackward=back)
            if button and self.press(button):
                if button == "parkingbrake":
                    self.park_t = self.clock()
                else:  # a gear press: confirmed when truck.displayed.gear changes
                    self.shift.update(t=self.clock(), tries=self.shift["tries"] + 1, gear=st.gear)
        self._drain()
        self._log()
        self._wait()
        return st

    def press(self, name, ms=None):
        """One press attempt. True if the plugin accepted the pulse; False if it was refused as busy (a pulse is
        still in progress) or the previous attempt is less than press_spacing ago. Accepted is not done: callers
        confirm the effect in telemetry and retry."""
        now = self.clock()
        if self.press_t is not None and now - self.press_t < self.cfg.press_spacing:
            return False
        self.press_t = now
        try:
            self.inputs.press(name, ms)
        except InputError as e:
            if "busy" not in str(e):
                raise Abort(f"press {name}: {e}") from e
            self.press_log.append((now, name, "busy"))
            return False
        self.press_log.append((now, name, "ok"))
        return True

    def press_wait(self, name, timeout=5.0, steer=None):
        """Press until the plugin accepts it (busy is retried every press_spacing), ticking in between."""
        end = self.clock() + timeout
        steer = self.cmd["cmd.steer"] if steer is None else steer
        while not self.press(name):
            if self.clock() > end:
                raise Abort(f"press {name}: refused until timeout")
            self.tick(steer, 0)

    def _wait(self):
        now = self.clock()
        self.next_t = max((self.next_t or now) + 1 / self.cfg.rate, now)
        self.sleep(max(0.0, self.next_t - now))

    def watch(self, fn):
        self.hooks.append(fn)
        self.tel.logging = True

    def _log(self):
        rows = self.tel.take()
        for r in rows:
            r.update(self.cmd)
            for h in self.hooks:
                h(r)
            if self.recording:
                self.rows.append(r)

    def hold(self, seconds, steer=0.0):
        end = self.clock() + seconds
        st = self.state()
        while self.clock() < end:
            st = self.tick(steer, 0)
        return st

    def stop(self, park=True, timeout=20.0, steer=None, extra=None):
        """Brake to a standstill (steering held), then set the parking brake. extra: log columns, as in tick()."""
        steer = self.cmd["cmd.steer"] if steer is None else steer
        end = self.clock() + timeout
        t_still = None
        while True:
            st = self.tick(steer, 0, extra=extra)
            now = self.clock()
            t_still = (t_still or now) if abs(st.v) < self.cfg.still else None
            if t_still is not None and now - t_still >= self.cfg.still_hold:
                break
            if now > end:
                raise Abort("could not stop")
        if park:
            self.set_parking(True)
        return st

    def set_parking(self, on, timeout=6.0, retry=1.2):
        """Toggle until telemetry agrees. A press that collides with one still in progress is dropped by the
        plugin ("busy"), so it is retried every `retry` s (measured in ATS 2026-11-25)."""
        st = self.state()
        if st.parking == on:
            return
        if abs(st.v) >= self.cfg.still:
            raise Abort("parking brake only at a standstill")
        end = self.clock() + timeout
        last = None
        while self.clock() < end:
            if (last is None or self.clock() - last >= retry) and self.press("parkingbrake"):
                last = self.clock()  # accepted; re-press only if telemetry has not changed after `retry`
            st = self.tick(self.cmd["cmd.steer"], 0)
            if st.parking == on:
                return
        raise Abort(f"parking brake did not turn {'on' if on else 'off'}")

    def drive(self, direction, distance, steer=lambda s, st: 0.0, speed=None, timeout=60.0, until=None):
        """Drive `distance` m of travel in `direction` (+1/-1), steer(s_travelled, state) each tick. Stops after.
        until(st) -> True ends the segment early. Returns (travelled, state)."""
        s, last, t0 = 0.0, None, self.clock()
        st = self.state()
        while s < distance:
            st = self.tick(steer(s, st), direction, speed)
            if st.gear == direction:
                if last is not None:
                    s += math.dist((st.x, st.z), last)
                last = (st.x, st.z)
            if until is not None and until(st):
                break
            if self.clock() - t0 > timeout:
                raise Abort("segment timeout")
        return s, self.stop(park=False, steer=self.cmd["cmd.steer"])

    def emergency(self, why=None):
        """Best effort, never raises: brake to a stop and park. If we cannot hold the session (game paused, no
        telemetry), ask the plugin's own fail-safe to park at the next standstill."""
        if why is not None:
            self.show(f"ABORT: {why.reason}")
        try:
            st = self.state()
            if st.paused or self.clock() - st.mono > self.cfg.stale:
                raise Abort("game paused or telemetry stale")
            if not self.armed:  # also after an external `stop`: braking is what it asked for
                self.arm(timeout=2.0)
            with self.resetting():  # no geofence / hitch / pause abort while stopping
                self.stop(park=True, timeout=20.0, steer=0.0)
        except Exception as e:  # noqa: BLE001 - this is the last line of defence
            self.show(f"emergency stop via plugin fail-safe ({e})")
            with contextlib.suppress(Exception):
                self.inputs.park()
        finally:
            self.close()

    # -- recording
    def start_recording(self):
        self.rows, self.recording, self.tel.logging = [], True, True
        self.tel.take()

    def save_recording(self, path, **meta):
        self.recording, self.tel.logging = False, bool(self.hooks)
        self._log()
        if not self.rows:
            return None
        write(path, self.rows, self.tel.hello, dict(self.tel.configs), list(self.tel.events),
              attempt_meta(self.tel.hello, device="plugin", **meta))
        return path


# ---- latency ---------------------------------------------------------------
def edge_delays(edges, rows, key, frac=0.5):
    """edges: [(wall_us, old, new)]. First row after each edge whose `key` is past frac of the way. ms list."""
    out = []
    for (t, a, b), nxt in zip(edges, [e[0] for e in edges[1:]] + [math.inf]):
        mid = a + frac * (b - a)
        for r in rows:
            v, w = r.get(key), r.get("wall_us")
            if v is None or w is None or w < t or w >= nxt:
                continue
            if (b > a and v >= mid) or (b < a and v <= mid):
                out.append((w - t) / 1e3)
                break
    return out


def summary(ms):
    if not ms:
        return None
    s = sorted(ms)
    return {"n": len(s), "median_ms": statistics.median(s), "p95_ms": s[min(len(s) - 1, int(0.95 * len(s)))],
            "max_ms": s[-1]}


def latency(driver, amp=0.3, hold=1.0, n=20):
    """Parked square wave. Steering only (truck must stand still with the parking brake on)."""
    st = driver.state()
    if abs(st.v) > driver.cfg.still or not st.parking:
        raise Abort("latency test needs a stopped truck with the parking brake on")
    driver.start_recording()
    edges, level = [], 0.0
    for i in range(n):
        new = amp if i % 2 == 0 else -amp
        edges.append((driver.wall_us(), level, new))
        level = new
        end = driver.clock() + hold
        while driver.clock() < end:
            driver.tick(level, 0)
    driver.hold(0.5)
    driver.recording = False
    rows = driver.rows
    return {"input": summary(edge_delays(edges, rows, "truck.input.steering")),
            "effective": summary(edge_delays(edges, rows, "truck.effective.steering")),
            "edges": len(edges), "frames": len(rows)}


# ---- quicksave / quickload -------------------------------------------------
class QuickSlot:
    """ATS has one quicksave slot. Tracks which checkpoint it holds and the pose saved there."""

    def __init__(self, driver, pose_tol=0.5, yaw_tol=0.0524):  # 3 deg
        self.d, self.holds, self.pose = driver, None, None
        self.pose_tol, self.yaw_tol = pose_tol, yaw_tol

    def save(self, name, settle=1.5):
        """Stop, set the parking brake (so the reload cannot creep away), quicksave."""
        d = self.d
        st = d.stop(park=True)
        with d.resetting():
            d.press_wait("quicksave")
            st = d.hold(settle)
            if not d.armed:
                d.arm()
        self.holds, self.pose = name, (st.x, st.z, st.yaw, st.hitch)
        return st

    def load(self, name, timeout=60.0):
        """Quickload and wait until telemetry shows the saved pose again, unpaused and still.
        Returns (seconds, evidence). Evidence of a reload: paused frames, timer_restart, a pose jump or a gap in
        the frame stream; without any, after 5 s, a reload onto the same spot is assumed ("none")."""
        if self.holds != name:
            raise Abort(f"the quicksave holds {self.holds}, not {name}")
        d, rate = self.d, self.d.cfg.rate
        with d.resetting():
            before = d.stop(park=False)
            t0, last_seq, last_new = d.clock(), d.tel.seq, d.clock()
            d.press_wait("quickload")
            evidence, stable = None, None
            while True:
                now = d.clock()
                if now - t0 > timeout:
                    raise Abort(f"quickload did not complete within {timeout} s (evidence: {evidence})")
                if d.armed:
                    d.tick(0.0, 0)  # keeps the session (and the brake) alive; errors are ignored here
                else:
                    d.sleep(1 / rate)
                    r = d.tel.row
                    if evidence is not None and r is not None and not r.get("paused") and now - r["mono"] < 0.2:
                        with contextlib.suppress(Abort):
                            d.arm(timeout=0.0)  # back in the game: brake while the pose settles
                if d.tel.seq != last_seq:
                    last_seq, last_new = d.tel.seq, now
                elif now - last_new > 0.3 and evidence is None:
                    evidence = "frame gap"
                r = d.tel.row
                st = truck_state(r, d.tel.configs) if r else None
                if st is None:
                    continue
                if evidence is None:
                    if r.get("paused"):
                        evidence = "paused"
                    elif r.get("timer_restart"):
                        evidence = "timer_restart"
                    elif math.dist((st.x, st.z), (before.x, before.z)) > 0.3:
                        evidence = "pose jump"
                    elif now - t0 > 5:
                        evidence = "none"
                ok = (evidence is not None and now - st.mono < d.cfg.stale and not st.paused
                      and st.hitch is not None and math.dist((st.x, st.z), self.pose[:2]) < self.pose_tol
                      and abs(wrap(st.yaw - self.pose[2])) < self.yaw_tol and abs(st.v) < d.cfg.still)
                stable = (stable or now) if ok else None
                if stable is not None and now - stable > 0.5:
                    break
            d.integ, d.still_since, d.next_t = 0.0, None, None
            if not d.armed:
                d.arm()
            d.inputs.drain()
        self.last_evidence = evidence
        return d.clock() - t0, evidence


# ---- CLI -------------------------------------------------------------------
def connect(port=None, messages=None):
    tel = Telemetry(messages).start()
    inputs = InputClient(port=port or ports.input_port())
    if not tel.wait(0, 5.0):
        inputs.close()
        raise Abort("no telemetry frames within 5 s (ATS running, in a truck, telemetry plugin installed?)")
    return inputs, tel


def summary_line(st):
    return {"speed": round(st.v, 3), "gear": st.row.get("truck.displayed.gear", st.row.get("truck.engine.gear")), "parking": st.parking,
            "paused": st.paused, "hitch_deg": None if st.hitch is None else round(math.degrees(st.hitch), 1),
            "steer_in": st.steer_in, "steer_eff": st.steer_eff, "x": round(st.x, 2), "z": round(st.z, 2),
            "yaw_deg": round(math.degrees(st.yaw), 1), "trailer": st.hitch is not None}


def status(port=None):
    out = {}
    try:
        with InputClient(port=port or ports.input_port()) as c:
            out["plugin"] = c.status()
    except OSError as e:
        out["plugin"] = f"unreachable: {e}"
    try:
        tel = Telemetry().start()
        if tel.wait(0, 3.0):
            st = truck_state(tel.row, tel.configs)
            out["truck"] = summary_line(st) if st else "no pose"
        else:
            out["truck"] = "no telemetry"
    except OSError as e:
        out["truck"] = f"unreachable: {e}"
    return out


def emergency_stop(inputs, tel, cfg=DriverConfig(), show=print, driver=None):
    """From any terminal: end whatever session is running, brake to a stop, set the parking brake.
    tel None (another program holds the single telemetry stream): disarm and let the plugin park; a running
    deploy runner sees the disarm, brakes to a stop and parks by itself."""
    with contextlib.suppress(InputError):
        inputs.disarm()
    if tel is None:
        show(json.dumps(inputs.park()))
        show("disarmed; plugin parks at the next standstill (a running deploy runner brakes and parks itself)")
        return
    cfg = replace(cfg, geofence=None)
    if driver is None:
        time.sleep(0.4)  # let the other session's release finish
        d = Driver(inputs, tel, cfg, show=show)
    else:
        d = driver(cfg, show)
    try:
        d.arm(timeout=3.0)
        with d.resetting():
            d.stop(park=True)
        show("stopped, parking brake on")
    except Abort as e:
        show(f"driver stop failed ({e}); plugin fail-safe will park at standstill")
        with contextlib.suppress(Exception):
            inputs.park()
    finally:
        d.close()


def confirm(a):
    if not getattr(a, "yard_confirmed", False):
        sys.exit("refusing to move the truck: park in an empty open area and pass --yard-confirmed")


def config_from(a):
    kw = {k: getattr(a, k) for k in ("creep", "speed_cap", "geofence", "max_pedal", "reverse_swap", "invert")
          if getattr(a, k, None) is not None}
    if getattr(a, "hitch_cap_deg", None) is not None:
        kw["hitch_cap"] = math.radians(a.hitch_cap_deg)
    return DriverConfig(**kw)


def add_common(p, moving=True):
    p.add_argument("--delay", type=float, default=0.0, help="seconds to click back into the game")
    p.add_argument("--invert", action="store_true", help="flip the steering sign sent to the game")
    p.add_argument("--sim", action="store_true", help="run against the in-process fake ATS (dry run)")
    if moving:
        p.add_argument("--yard-confirmed", action="store_true", help="you confirm the area around the truck is empty")
        p.add_argument("--geofence", type=float, default=25.0, help="m from the start position")
        p.add_argument("--speed-cap", type=float, default=2.0)
        p.add_argument("--hitch-cap-deg", type=float, default=50.0)
        p.add_argument("--max-pedal", type=float, default=0.5)
        p.add_argument("--creep", type=float, default=1.0)
        p.add_argument("--reverse-swap", action="store_true")
        p.add_argument("--record", help="Parquet path for the frames of this run")


def run_cli(a, show=print):
    world = None
    if getattr(a, "sim", False):
        from .fake_ats import FakeATS
        world = FakeATS()
    if a.command == "status":
        if world:
            show(json.dumps({"plugin": world.inputs.status(), "truck": summary_line(truck_state(
                world.tel.row, world.tel.configs))}, indent=2))
        else:
            show(json.dumps(status(), indent=2))
        return 0
    cfg = config_from(a)
    if a.command == "stop":
        if world:
            emergency_stop(world.inputs, world.tel, cfg, show, driver=world.driver)
            return 0
        with InputClient(port=ports.input_port()) as inputs:
            tel = Telemetry().start()
            emergency_stop(inputs, tel if tel.wait(0, 1.5) else None, cfg, show)
        return 0
    if world:
        inputs, tel, slot_file = world.inputs, world.tel, world.slot_file
        d = world.driver(cfg, show)
    else:
        from .virtual import SLOT_FILE as slot_file
        inputs, tel = connect()
        time.sleep(max(getattr(a, "delay", 0.0), 0.0))
        d = Driver(inputs, tel, cfg, show=show)
    try:
        if a.command == "steer":
            st = d.state()
            if abs(st.v) > cfg.still:
                raise Abort("steer test only while stopped")
            inputs.arm(invert=cfg.invert)  # steering only: pedals stay with the keyboard
            d.armed = True
            t0 = d.clock()
            while d.clock() - t0 < a.seconds:
                d.inputs.live(human=d.steer_command(a.value, st))
                d._drain()
                d.sleep(1 / cfg.rate)
                st = d.state()
            show(json.dumps({"sent": a.value, **summary_line(st)}))
            return 0
        d.arm()
        d.set_anchor()
        if getattr(a, "record", None):
            d.start_recording()
        if a.command == "creep":  # raw pedal: fixed throttle for a few seconds, no speed loop
            want = 1 if a.direction == "forward" else -1
            end = d.clock() + 20
            while d.state().gear != want or d.state().parking:  # shift / release at standstill
                d.tick(0.0, want, speed=0.0)
                if d.clock() > end:
                    raise Abort("could not engage gear or release the parking brake")
            swap = cfg.reverse_swap and want < 0
            t0, top = d.clock(), 0.0
            while d.clock() - t0 < a.seconds:
                st = d.state()
                d.check(st)
                top = max(top, abs(st.v))
                d.inputs.live(human=0.0, aforward=0.0 if swap else a.throttle, abackward=a.throttle if swap else 0.0)
                d._drain()
                d.sleep(1 / cfg.rate)
            show(json.dumps({"top_speed": round(top, 3), "after_throttle": summary_line(d.state())}))
            d.stop(park=True)
        elif a.command == "drive":
            want = 1 if a.direction == "forward" else -1
            s, _ = d.drive(want, a.distance, lambda s, st: a.steer, speed=a.speed)
            d.stop(park=True)
            show(json.dumps({"travelled_m": round(s, 2), **summary_line(d.state())}))
        elif a.command in ("save", "load"):
            from .virtual import load_slot, store_slot
            slot = QuickSlot(d)
            if a.command == "save":
                slot.save("manual")
                store_slot("manual", "manual", slot.pose, path=slot_file)
                show(json.dumps({"saved_pose": slot.pose}))
            else:
                saved = load_slot("manual", path=slot_file)
                if saved is None:
                    raise Abort("no pose from `save` on record (data/deploy/quickslot.json)")
                slot.holds, slot.pose = "manual", tuple(saved["pose"])
                sec, evidence = slot.load("manual")
                show(json.dumps({"reset_s": round(sec, 2), "evidence": evidence, **summary_line(d.state())}))
        elif a.command == "latency":
            show(json.dumps(latency(d, a.amp, a.hold, a.edges), indent=2))
        if getattr(a, "record", None):
            show(f"saved {d.save_recording(a.record, notes=a.command)}")
        d.close()
        return 0
    except KeyboardInterrupt:
        d.emergency(Abort("Ctrl-C"))
        return 1
    except Abort as e:
        d.emergency(e)
        return 2
    finally:
        d.close()
        inputs.close()


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m deploy.ats_driver", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    s = sub.add_parser("status", help="plugin + truck state, read-only")
    s.add_argument("--sim", action="store_true")
    add_common(sub.add_parser("stop", help="emergency: release, brake, parking brake"), moving=False)
    s = sub.add_parser("steer", help="constant steering while parked; pedals stay with the keyboard")
    s.add_argument("--value", type=float, default=0.2)
    s.add_argument("--seconds", type=float, default=3.0)
    add_common(s, moving=False)
    s = sub.add_parser("creep", help="fixed throttle for a few seconds, then brake and park")
    s.add_argument("--direction", choices=("forward", "reverse"), required=True)
    s.add_argument("--throttle", type=float, default=0.1)
    s.add_argument("--seconds", type=float, default=2.0)
    add_common(s)
    s = sub.add_parser("drive", help="closed-loop creep for a distance")
    s.add_argument("--direction", choices=("forward", "reverse"), required=True)
    s.add_argument("--distance", type=float, default=2.0)
    s.add_argument("--speed", type=float, default=1.0)
    s.add_argument("--steer", type=float, default=0.0)
    add_common(s)
    add_common(sub.add_parser("save", help="stop, quicksave, remember the pose"))
    add_common(sub.add_parser("load", help="quickload; waits for the pose recorded by `save`, prints reset time"))
    s = sub.add_parser("latency", help="parked steering steps; delays to input and effective steering")
    s.add_argument("--amp", type=float, default=0.3)
    s.add_argument("--hold", type=float, default=1.0)
    s.add_argument("--edges", type=int, default=20)
    add_common(s, moving=False)
    a = ap.parse_args(argv)
    if a.command in ("creep", "drive", "save", "load"):
        confirm(a)
    try:
        return run_cli(a)
    except (Abort, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
