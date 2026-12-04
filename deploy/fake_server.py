"""Stand-alone fake ATS: both plugins' TCP protocols over a lofisim world, so every tool runs without the game.

    uv run --no-sync python -m deploy.fake_server --telemetry-port 46890 --input-port 46891 \\
        --scenario-start scenarios/alley_dock_v1_vnl56_virtual_<stamp>.yaml [--speed 4]
    CDL_PORT_BASE=46890 uv run --no-sync python -m deploy.status        (any tool, pointed at the fake)
    uv run --no-sync python -m deploy.fake_server ctl pause | unpause | focus off | focus on | state | quit

Telemetry (plugin/src/telemetry.cpp): JSON lines, one client at a time; hello and every config on connect, then a
frame per 1/60 s of game time and a {"t":"state"} message on pause / unpause. Input (plugin/input): JSON lines
for up to 4 clients with the same commands, replies, errors, 200 ms watchdogs (wall clock), fades, slew, pedal caps,
button pulses with the 4-deep press queue, fail-safe park and per-frame "out" records. The control port (default
telemetry + 9) takes {"cmd": "pause" | "unpause" | "focus" (value) | "pose" | "speed" | "state" | "quit"};
SIGUSR1 toggles pause and SIGUSR2 toggles focus. Without focus the game keeps running but stops polling the
device, as when ATS is in the background.

The game side follows what was measured in ATS 1.62 (deploy/ats_driver.py DriverConfig): the semantical steering
input is a RATE command (+u steers right, ~0.625/s of effective steering at |u| = 1, 0 holds), the automatic
selector steps R <- N -> D on gearup / geardown (geardrive / gearreverse do nothing), aforward = throttle,
abackward = brake. --steer-model position / --shift-mode direct give deploy.fake_ats's simpler game instead.
Longitudinal dynamics, idle creep, braking and quickload timing are deploy.fake_ats ASSUMPTIONS, not ATS.
"""
import argparse
import collections
import contextlib
import json
import math
import os
import selectors
import signal
import socket
import sys
import time
from pathlib import Path

import torch
import yaml

from ats_bridge import ports
from lofisim import kinematics as K

from .fake_ats import FakeATS
from .input_client import BUTTONS

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RIG = ROOT / "scenarios/alley_dock_v1_vnl56.yaml"
GAME_PORTS = range(45890, 45900)  # never SO_REUSEADDR these: a bind must fail while ATS holds them

# plugin/input/src/input.cpp constants
VERSION = "0.2.2"
STALE, FADE, DEF_SLEW, PED_RATE, MAX_FDT = 0.2, 0.3, 4.0, 1.0, 1 / 30
PARK_STILL, PARK_HOLD, PARK_WAIT, PARK_VERIFY = 0.05, 0.3, 120.0, 1.5
MAX_CLIENTS, MAX_LINE, PRESS_Q, MIN_DOWN, MIN_UP = 4, 4096, 4, 2, 2
IN_NAME = ("steering", "aforward", "abackward", *BUTTONS)  # 21, the plugin's order
DISARMED, ARMED, RELEASING = "disarmed", "armed", "releasing"
TEL_QUEUE = 4000  # telemetry lines waiting for a slow client; the oldest are dropped (counted in "dropped")


def _toward(v, target, step):
    return min(target, v + step) if v < target else max(target, v - step)


def _clamp(v, lo, hi):
    return min(hi, max(lo, v))


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _reject_constant(name):
    raise ValueError(name)


def dumps(m):
    return json.dumps(m, separators=(",", ":")).encode() + b"\n"


class Pulse:
    __slots__ = ("frames", "held", "len", "phase")

    def __init__(self):
        self.phase, self.frames, self.held, self.len = "idle", 0, 0.0, 0.0


class Cmd:
    """What clients asked for (the plugin's Cmd)."""

    def __init__(self, now=-1e9):
        self.route, self.invert, self.steer, self.repeat = "semantical", False, True, False
        self.slew, self.max_pedal, self.pulse = DEF_SLEW, 0.5, 0.12
        self.scripted = self.sine = False
        self.human = self.expert = self.lam = self.hz = self.t0 = 0.0
        self.last_h = self.last_e = self.last_any = now
        self.ped, self.last_p, self.ped_on = [0.0, 0.0], [-1e9, -1e9], [False, False]


class Plugin:
    """plugin/input emulated: network side (handle) and game side (game_frame, once per world step).
    Watchdogs use the wall clock (clients send on it); fades, slew and pulses use game time."""

    def __init__(self, world, wall=time.monotonic, log=None):
        self.w, self.wall, self.log = world, wall, log or (lambda *_: None)
        self.state, self.owner = DISARMED, 0
        self.cmd = Cmd()
        self.trust = self.htrust = self.out = 0.0
        self.ped_out, self.ped_claim = [0.0, 0.0], [False, False]
        self.alive = self.used_pedals = self.lost = False
        self.pulses = {b: Pulse() for b in BUTTONS}
        self.queue = {b: collections.deque() for b in BUTTONS}
        self.press_dropped = 0
        self.park, self.park_req = "idle", False
        self.park_deadline = self.still_since = self.park_verify = 0.0
        self.last_poll = -1e9
        self.recs = []  # "out" records for subscribers, taken by the server
        self.want_recs = False
        self.game = (None, 0.0, 0.0)  # (steering value handed to the game or None = silent, aforward, abackward)
        self.last_rec = None

    # FakeATS.button("pause" / "quickload") sets inputs.armed = False: the device is deactivated
    @property
    def armed(self):
        return self.state == ARMED

    @armed.setter
    def armed(self, v):
        if not v and self.state != DISARMED:
            self.drop()

    def polled(self):
        return self.wall() - self.last_poll < 0.5

    # ---- network side
    def handle(self, cid, line):
        """One line from client cid -> list of reply dicts."""
        try:
            o = json.loads(line, parse_constant=_reject_constant)
        except ValueError:
            return [self.error("malformed")]
        if not isinstance(o, dict) or any(isinstance(v, (dict, list)) or v is None for v in o.values()):
            return [self.error("malformed")]
        now, c = self.wall(), self.cmd
        if "cmd" not in o:
            keys = set(o)
            ok = keys <= {"human", "expert", "lam", "aforward", "abackward"} and all(_num(v) for v in o.values())
            if not ok or ("expert" in o) != ("lam" in o) or not keys:
                return [self.error("bad data message")]
            if self.owner != cid:
                return [self.error("not armed by this client")]
            if ("human" in o or "expert" in o) and not c.steer:
                return [self.error("steering not claimed: arm with steer true")]
            if ("aforward" in o or "abackward" in o) and c.route != "semantical":
                return [self.error("pedals need the semantical device")]
            c.last_any = now
            if ("human" in o or "expert" in o) and c.scripted:
                c.scripted = c.sine = False
                c.human = c.expert = c.lam = 0.0
            if "human" in o:
                c.human, c.last_h = _clamp(o["human"], -1, 1), now
            if "expert" in o:
                c.expert, c.lam, c.last_e = _clamp(o["expert"], -1, 1), _clamp(o["lam"], 0, 1), now
            for i, k in enumerate(("aforward", "abackward")):
                if k in o:
                    c.ped[i], c.last_p[i], c.ped_on[i] = _clamp(o[k], 0, 1), now, True
            return []
        k = o["cmd"]
        if not isinstance(k, str):
            return [self.error("malformed")]
        only = lambda *ks: set(o) <= {"cmd", *ks}
        if k == "disarm" and only():
            self.disarm()
            return [self.status(cid)]
        if k == "status" and only():
            return [self.status(cid)]
        if k == "subscribe" and only():
            return ["subscribe", self.status(cid)]
        if k == "park" and only():
            self.park_req = True
            return [self.status(cid)]
        if k == "arm":
            return [self.arm(cid, o, now)]
        if k not in ("ping", "constant", "sine", "blend", "press", "release"):
            return [self.error("unknown command")]
        if self.owner != cid:
            return [self.error("not armed by this client")]
        if k == "ping":
            if not only():
                return [self.error("bad ping")]
            c.last_any = now
            if c.scripted:
                c.last_h = c.last_e = now
            return []
        if k == "press":
            ms = o.get("ms", -1)
            if not only("input", "ms") or not isinstance(o.get("input"), str) or not _num(ms) or \
                    (ms != -1 and not 20 <= ms <= 2000):
                return [self.error("bad press (ms 20-2000)")]
            name = o["input"]
            if name not in BUTTONS:
                return [self.error("unknown button")]
            if not (c.route == "semantical" and self.state == ARMED):
                return [self.error("buttons need an armed semantical session")]
            q = self.queue[name]
            if len(q) >= PRESS_Q:
                return [self.error("busy: press queue full, retry")]
            c.last_any = now
            q.append(c.pulse if ms < 0 else ms / 1000)
            ahead = len(q) - 1 + (self.pulses[name].phase == "down")
            return [{"t": "pressed", "input": name, "ahead": ahead}]
        if k == "release":
            which = o.get("input")
            if not only("input") or which not in ("aforward", "abackward", "pedals"):
                return [self.error("release takes aforward, abackward or pedals")]
            c.last_any = now
            for j, nm in enumerate(("aforward", "abackward")):
                if which in (nm, "pedals"):
                    c.ped_on[j] = False
            return []
        constant = k == "constant"
        allowed = ("value",) if constant else ("amp", "hz", "human") if k == "blend" else ("amp", "hz")
        if not only(*allowed) or (constant and "value" not in o) or not all(_num(o[a]) for a in o if a != "cmd"):
            return [self.error("bad script")]
        hz = o.get("hz", 0.1)
        if not 0 < hz <= 2:
            return [self.error("hz must be in (0, 2]")]
        if not c.steer:
            return [self.error("steering not claimed: arm with steer true")]
        c.scripted, c.sine, c.hz, c.t0 = True, not constant, hz, now
        c.expert = _clamp(o.get("value", 0.0) if constant else o.get("amp", 0.2), -1, 1)
        c.human, c.lam = _clamp(o.get("human", 0.0), -1, 1), 0.5 if k == "blend" else 1.0
        c.last_h = c.last_e = c.last_any = now
        return []

    @staticmethod
    def error(why):
        return {"t": "error", "error": why}

    def arm(self, cid, o, now):
        if not set(o) <= {"cmd", "route", "invert", "slew", "steer", "max_pedal", "pulse_ms", "repeat"}:
            return self.error("bad arm (slew: 0 = off, else 0.5-100; max_pedal 0-1; pulse_ms 20-2000)")
        route, inv, slew = o.get("route", "semantical"), o.get("invert", False), o.get("slew", DEF_SLEW)
        steer, mp, pu, rp = o.get("steer", True), o.get("max_pedal", 0.5), o.get("pulse_ms", 120), o.get("repeat", False)
        if route not in ("semantical", "generic") or not all(isinstance(b, bool) for b in (inv, steer, rp)) or \
                not all(_num(v) for v in (slew, mp, pu)) or (slew != 0 and not 0.5 <= slew <= 100) or \
                not 0 <= mp <= 1 or not 20 <= pu <= 2000:
            return self.error("bad arm (slew: 0 = off, else 0.5-100; max_pedal 0-1; pulse_ms 20-2000)")
        if route == "generic" and not steer:
            return self.error("the generic device only steers")
        if self.owner or self.state != DISARMED:
            return self.error("already armed or releasing")
        if not self.polled():
            return self.error("game is not polling this device")
        self.owner = cid
        c = self.cmd = Cmd(now)
        c.route, c.invert, c.slew, c.steer, c.max_pedal, c.pulse, c.repeat = route, inv, slew, steer, mp, pu / 1e3, rp
        self.trust = self.htrust = self.out = 0.0
        self.used_pedals = self.lost = False
        self.alive = True
        if self.park in ("waiting", "pressed"):
            self.park = "cancelled"
        self.state = ARMED
        self.log(f"input: armed by client {cid} ({route}{'' if steer else ', no steering'})")
        return {"t": "armed"}

    def disarm(self):
        """Any client. Steering fades out (state releasing), then the plugin is silent and needs a new arm."""
        self.owner = 0
        if self.state == ARMED:
            self.state = RELEASING
            self.log("input: disarm requested, releasing")

    def lost_client(self, cid):
        if self.owner == cid:  # lost the driving client: release, and park if it was driving the pedals
            self.lost = True
            self.disarm()

    def status(self, cid):
        w, c = self.w, self.cmd
        held = self._held()
        seen = {n: 0 for n in IN_NAME}
        steer, f, b = self.game
        seen["steering"] = 0 if steer is None else round(steer * 1000)
        seen["aforward"], seen["abackward"] = round(f * 1000), round(b * 1000)
        for n, p in self.pulses.items():
            seen[n] = 1000 if p.phase == "down" else 0
        return {"t": "status", "version": VERSION, "state": self.state, "owner": self.owner == cid and cid != 0,
                "route": c.route, "out_milli": round(self.out * 1000), "steer": self.state != DISARMED and c.steer,
                "inputs": len(IN_NAME),
                "pedals": {k: round(self.ped_out[i] * 1000) if self.ped_claim[i] else -1
                           for i, k in enumerate(("aforward", "abackward"))},
                "buttons_down": [n for n, p in self.pulses.items() if p.phase == "down"], "park": self.park,
                "telemetry": {"ok": True, "speed_milli": round(w.speed() * 1000), "parking": w.parking,
                              "gear": w.engine_gear()},
                "semantical": {"registered": True, "polled": self.polled()},
                "generic": {"registered": True, "polled": self.polled()},
                "seen_milli": {"semantical": seen, "generic": {"steering": 0}}, "held": held,
                "pending_release": [], "all_released": not held,
                "press_queue": {n: len(q) for n, q in self.queue.items() if q}, "press_dropped": self.press_dropped,
                "fake": True}

    def _held(self):
        out = ["steering"] if self.state != DISARMED and self.cmd.steer else []
        out += [n for i, n in enumerate(("aforward", "abackward")) if self.ped_claim[i]]
        return out + [n for n, p in self.pulses.items() if p.phase == "down"]

    # ---- game side
    def _release_sem(self):
        self.ped_claim, self.ped_out = [False, False], [0.0, 0.0]
        for p in self.pulses.values():
            if p.phase == "down":
                p.phase, p.frames = "gap", 0

    def drop(self):
        """Device deactivated (pause, menu, focus, load): neutral at once, disarmed."""
        self.trust = self.htrust = self.out = 0.0
        self._release_sem()
        if self.state != DISARMED:
            self.log("input: device deactivated (pause, focus, load): disarmed")
        self.state, self.alive, self.owner = DISARMED, False, 0
        self.game = (None, 0.0, 0.0)

    def _start_park(self, now):
        if self.park not in ("waiting", "pressed"):
            self.park, self.park_deadline, self.still_since = "waiting", now + PARK_WAIT, None

    def _start_pulse(self, name, length):
        p = self.pulses[name]
        p.phase, p.frames, p.held, p.len = "down", 0, 0.0, length
        self.w.button(name)  # the game takes the press on the rising edge

    def game_frame(self, dt, polled):
        now = self.wall()
        if not polled:
            if self.state != DISARMED:
                self.drop()
            self.game = (None, 0.0, 0.0)
            return
        fdt = min(dt, MAX_FDT)
        self.last_poll = now
        c = self.cmd
        if self.park_req:
            self.park_req = False
            self._start_park(now)
        steer_val = None
        if self.state != DISARMED:
            rel = self.state == RELEASING
            dt = _clamp(dt, 0.0, 0.1)
            hu = ex = lam = 0.0
            if c.steer:
                h_ok = not rel and now - c.last_h <= STALE
                e_ok = h_ok and now - c.last_e <= STALE
                self.htrust = _toward(self.htrust, 1.0 if h_ok else 0.0, dt / FADE)
                self.trust = _toward(self.trust, 1.0 if e_ok else 0.0, dt / FADE)
                ex = c.expert * math.sin(2 * math.pi * c.hz * (now - c.t0)) if c.sine else c.expert
                lam, hu = c.lam * self.trust, c.human * self.htrust
                want = _clamp(lam * ex + (1 - lam) * hu, -1.0, 1.0)
                self.out = _toward(self.out, want, c.slew * dt) if c.slew > 0 else want
                done = not h_ok and self.htrust <= 0 and self.trust <= 0 and abs(self.out) < 1e-3
                if done:
                    self.out = 0.0
                steer_val = -self.out if c.invert else self.out
                self.alive = h_ok
            else:
                self.alive = not rel and now - c.last_any <= STALE
                done = not self.alive
            if c.route == "semantical":
                for i in range(2):
                    if self.alive and c.ped_on[i] and now - c.last_p[i] <= STALE:
                        target = _clamp(c.ped[i], 0.0, c.max_pedal)
                        self.ped_out[i] = target if target < self.ped_out[i] else \
                            _toward(self.ped_out[i], target, PED_RATE * dt)
                        self.ped_claim[i], self.used_pedals = True, True
                    else:
                        self.ped_claim[i], self.ped_out[i] = False, 0.0
                if not self.alive:
                    self._release_sem()
            if self.want_recs:
                self.recs.append({"t": "out", "wall_us": time.time_ns() // 1000, "state": self.state,
                                  "out": self.out, "human": hu, "expert": ex, "lam": lam,
                                  "aforward": self.ped_out[0], "abackward": self.ped_out[1]})
            if done:
                if (self.lost or not rel) and self.used_pedals and c.route == "semantical":
                    self._start_park(now)
                self._release_sem()
                why = "released" if rel and not self.lost else "client lost" if self.lost else "watchdog (no command for 200 ms)"
                self.log(f"input: session ended: {why}; park {self.park}")
                self.state, self.owner = DISARMED, 0
        self._park_step(now)
        session = self.state == ARMED and c.route == "semantical" and self.alive
        for name, p in self.pulses.items():
            if p.phase == "down" and p.frames >= MIN_DOWN and p.held >= p.len - 1e-9:
                p.phase, p.frames = "gap", 0
            elif p.phase == "gap":
                p.frames += 1
                if p.frames >= MIN_UP:
                    p.phase = "idle"
            q = self.queue[name]
            if session and p.phase == "idle" and q:
                self._start_pulse(name, q.popleft())
            elif not session and q:  # session over: queued presses are void
                self.press_dropped += len(q)
                q.clear()
            if p.phase == "down":
                if p.frames > 0:
                    p.held += fdt
                p.frames += 1
        f = self.ped_out[0] if self.ped_claim[0] else 0.0
        b = self.ped_out[1] if self.ped_claim[1] else 0.0
        self.game = (steer_val, f, b)

    def _park_step(self, now):
        w = self.w
        if self.park == "waiting":
            if w.parking:
                self.park = "engaged"
            elif now > self.park_deadline:
                self.park = "timeout"
            elif abs(w.speed()) < PARK_STILL:
                self.still_since = self.still_since if self.still_since is not None else now
                if now - self.still_since >= PARK_HOLD and self.pulses["parkingbrake"].phase == "idle":
                    self._start_pulse("parkingbrake", max(self.cmd.pulse, 0.1))
                    self.park_verify, self.park = now + PARK_VERIFY, "pressed"
            else:
                self.still_since = None
        elif self.park == "pressed":
            if w.parking:
                self.park = "engaged"
            elif now > self.park_verify:
                self.park = "not_confirmed"


# ---- the game world -----------------------------------------------------------
def rig_geometry(spec):
    r = spec["rig"]
    return {"L1": float(r["tractor"]["L1"]), "hitch_offset": float(r["tractor"]["hitch_offset"]),
            "L2": float(r["trailer"]["L2"]), "max_steer": float(r.get("max_steer", 0.698))}


def config_messages(L1, h, L2, track=2.058):
    """Config events shaped like ATS's (VNL tandem tractor, 2-axle 53 ft van): model origins are NOT at the axles,
    as in the game, so rig_params() and truck_state() are exercised. rig_params gives L1, h, L2 back exactly."""
    rz, tandem = 2.7415, 0.6563  # tractor rear tandem centre behind the truck origin, half axle spread
    hook_t, spread = -3.38, 0.6982  # trailer kingpin ahead of the trailer origin, half axle spread
    az = hook_t + L2

    def wheel(i, x, z, steer, powered=False, r=0.507):
        return {f"wheel.position[{i}]": [x, 0.511, z], f"wheel.steerable[{i}]": steer,
                f"wheel.simulated[{i}]": True, f"wheel.radius[{i}]": r, f"wheel.powered[{i}]": powered}
    truck = {"brand_id": "fake", "brand": "Fake", "id": "vehicle.fake.lofisim", "name": "lofisim tractor",
             "gears.forward": 12, "gears.reverse": 4, "hook.position": [0.0, 1.0, rz - h], "wheels.count": 6}
    for i, (x, z, s) in enumerate(((-track / 2, rz - L1, True), (track / 2, rz - L1, True),
                                   (-0.911, rz - tandem, False), (0.911, rz - tandem, False),
                                   (-0.911, rz + tandem, False), (0.911, rz + tandem, False))):
        truck |= wheel(i, x, z, s, powered=not s)
    trailer = {"id": "fake.box_53ft", "hook.position": [0.0, 1.0, hook_t], "wheels.count": 4}
    for i, (x, z) in enumerate(((-0.975, az - spread), (0.975, az - spread), (-0.975, az + spread),
                                (0.975, az + spread))):
        trailer |= wheel(i, x, z, False, r=0.52)
    cfg = {"bus_job": {}, "car_job": {}, "controls": {"shifter.type": "automatic"}, "job": {},
           "trailer": trailer, "trailer.0": trailer, **{f"trailer.{i}": {} for i in range(1, 10)}, "truck": truck}
    return [{"t": "config", "id": k, "attrs": v} for k, v in sorted(cfg.items())], rz, az, track


class GameWorld(FakeATS):
    """deploy.fake_ats's world (lofisim plant, longitudinal model, gears, parking brake, pause, quickload) with the
    input plugin emulated by Plugin and the game-side steering / shifting measured in ATS."""

    def __init__(self, x, z, yaw, hitch, geom, steer_model="rate", shift_mode="updown", steer_rate=0.625,
                 creep=0.3, emit=None):
        self._emit = None  # FakeATS.__init__ calls frame() before we are ready
        super().__init__(x=x, z=z, yaw=yaw, hitch=hitch, creep=creep, **geom)
        self.inputs = Plugin(self)
        self.geom, self.steer_model, self.shift_mode, self.steer_rate = geom, steer_model, shift_mode, steer_rate
        self.configs, self.rz, self.az, self.track = config_messages(geom["L1"], geom["hitch_offset"], geom["L2"])
        self.focused, self.was_paused, self.game_us = True, False, 0
        self.thr = self.brk = 0.0
        self.hello = {"t": "hello", "plugin_version": "0.1.0+fake", "game_id": "ats",
                      "game_name": "Fake ATS (deploy.fake_server) 1.62.2.2s", "telemetry_game_version": "1.18",
                      "unavailable": []}
        self._emit = emit

    def speed(self):
        return float(self.state[0, K.V])

    def engine_gear(self):  # measured: 0 at a standstill with the parking brake on
        return 0 if self.parking and abs(self.speed()) < 0.05 else self.gear

    def button(self, name):
        if self.shift_mode == "updown" and name in ("gearreverse", "geardrive", "gear0"):
            return  # real automatic: these mixes do nothing
        super().button(name)

    def teleport(self, x, z, yaw, hitch):
        self.state = torch.tensor([[x, z, yaw, hitch, 0.0, 0.0]])
        self.steer_in = self.steer_eff = 0.0
        self.parking = True

    def step(self, dt):
        self.game_us += int(dt * 1e6)
        self.inputs.game_frame(dt, self.focused and not self.paused and self.loading is None)
        super().step(dt)

    def physics(self, dt):
        steer, thr, brk = self.inputs.game
        self.thr, self.brk = thr, brk
        if self.steer_model == "rate":  # measured: rate command, +u steers right, 0 holds
            u = 0.0 if steer is None else steer
            self.steer_in = -u if u else 0.0  # telemetry is CCW-positive
            self.steer_eff = _clamp(self.steer_eff - u * self.steer_rate * dt, -1.0, 1.0)
        else:  # analog position (deploy.fake_ats); the plugin already slewed it
            self.steer_in = 0.0 if steer is None else steer
            self.steer_eff += _clamp(self.steer_in - self.steer_eff, -2.0 * dt, 2.0 * dt)
        # longitudinal: deploy.fake_ats.FakeATS.physics, unchanged
        v = float(self.state[0, K.V])
        if self.parking:
            a = -math.copysign(min(abs(v) / dt, 6.0), v)
        else:
            a = self.gear * 1.5 * thr - math.copysign(4.0 * brk + 0.05, v) if abs(v) > 1e-3 else self.gear * 1.5 * thr
            if self.gear and thr == 0 and brk == 0:  # idle creep
                a += 0.6 * (self.gear * self.creep - v)
            if abs(v) < 0.05 and brk > 0.05 and thr == 0:
                a = -v / dt
        v_new = v + a * dt
        if v != 0 and v * v_new < 0 and (brk > 0 or self.parking):
            v_new = 0.0
        st = self.state.clone()
        st[0, K.STEER] = self.steer_eff * self.p.max_steer
        self.state = K.advance(st, torch.tensor([v_new]), torch.tensor([self.steer_eff]), self.p, dt)

    def summary(self):
        s = self.state[0]
        return {"t": round(self.t, 3), "x": round(float(s[K.X]), 3), "z": round(float(s[K.Z]), 3),
                "yaw_deg": round(math.degrees(float(s[K.YAW])), 2), "hitch_deg": round(math.degrees(float(s[K.HITCH])), 2),
                "v": round(float(s[K.V]), 3), "gear": self.gear, "parking": self.parking, "paused": self.paused,
                "focused": self.focused, "loading": self.loading is not None, "plugin": self.inputs.state,
                "steer_eff": round(self.steer_eff, 4)}

    def frame(self):
        if self._emit is None:
            return
        if self.paused != self.was_paused:
            self.was_paused = self.paused
            self._emit({"t": "state", "paused": self.paused})
        s = self.state[0]
        x, z, yaw, v, d = (float(s[i]) for i in (K.X, K.Z, K.YAW, K.V, K.STEER))
        ax = K.trailer_axle(self.state, self.p)[0]
        y2 = float(K.trailer_yaw(self.state)[0])
        ox, oz = x - math.sin(yaw) * self.rz, z - math.cos(yaw) * self.rz  # model origin ahead of the rear axle
        tx, tz = float(ax[0]) - math.sin(y2) * self.az, float(ax[1]) - math.cos(y2) * self.az
        L1, half = self.geom["L1"], self.track / 2
        t = math.tan(d)
        dl, dr = math.atan(L1 * t / (L1 - half * t)), math.atan(L1 * t / (L1 + half * t))  # left, right wheel
        rev = self.gear < 0
        self.seq += 1
        ch = {"truck.world.placement": [ox, 0.0, oz, yaw, 0.0, 0.0],
              "truck.local.velocity.linear": [0.0, 0.0, -v], "truck.local.velocity.angular": [0.0, v * t / L1, 0.0],
              "truck.speed": v, "truck.engine.rpm": 650.0 + 600.0 * self.thr, "truck.engine.gear": self.engine_gear(),
              "truck.displayed.gear": self.gear, "truck.input.steering": self.steer_in,
              "truck.input.throttle": self.thr, "truck.input.brake": self.brk, "truck.input.clutch": 0.0,
              "truck.effective.steering": self.steer_eff, "truck.effective.throttle": self.thr,
              "truck.effective.brake": self.brk, "truck.effective.clutch": 0.0, "truck.brake.parking": self.parking,
              "truck.engine.enabled": True, "truck.electric.enabled": True, "truck.light.reverse": rev,
              "truck.wheel.steering": [dl, dr, 0.0, 0.0, 0.0, 0.0], "trailer.connected": True,
              "trailer.world.placement": [tx, 0.0, tz, y2, 0.0, 0.0]}
        self._emit({"t": "frame", "seq": self.seq, "wall_us": time.time_ns() // 1000, "render_us": self.game_us,
                    "sim_us": self.game_us, "paused_sim_us": self.sim_us, "timer_restart": self.timer_restart,
                    "paused": self.paused, "dropped": 0, "ch": ch})


# ---- start pose ------------------------------------------------------------------
def _floats(s, n_min, n_max, what):
    v = [float(p) for p in s.split(",")]
    if not n_min <= len(v) <= n_max:
        raise argparse.ArgumentTypeError(f"{what}: expected {n_min}-{n_max} comma-separated numbers")
    return v


def start_pose(a, spec):
    """World rear-axle pose (x, z, yaw, hitch) in rad."""
    if a.pose:
        x, z, yd, hd = (_floats(a.pose, 3, 4, "--pose") + [0.0])[:4]
        return x, z, math.radians(yd), math.radians(hd)
    o = spec.get("world_origin") or {}
    origin = (o.get("x") or 0.0, o.get("z") or 0.0, o.get("yaw") or 0.0)  # base spec: scenario frame = world
    st = spec["start"]
    sx, sz = st["tractor_rear_axle"]
    syaw, sh = st["tractor_yaw"], st.get("hitch", 0.0)
    if a.at:
        v = _floats(a.at, 3, 4, "--at")
        sx, sz, syaw = v[0], v[1], math.radians(v[2])
        sh = math.radians(v[3]) if len(v) > 3 else 0.0
    c, s = math.cos(origin[2]), math.sin(origin[2])
    x, z = origin[0] + c * sx + s * sz, origin[1] - s * sx + c * sz  # ats_bridge.geometry.local_to_world
    return x, z, syaw + origin[2], sh


# ---- server ------------------------------------------------------------------------
class Conn:
    def __init__(self, sock, kind, cid):
        self.sock, self.kind, self.id = sock, kind, cid
        self.inbuf, self.out = b"", bytearray()
        self.sub, self.dead = False, False


def listen(port, host="127.0.0.1"):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    if port not in GAME_PORTS:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        s.bind((host, port))
    except OSError as e:
        s.close()
        raise OSError(f"cannot listen on {host}:{port} ({e.strerror}). Is ATS (or another fake_server) running? "
                      f"Use other ports, e.g. --telemetry-port 46890 --input-port 46891") from e
    s.listen(8)
    s.setblocking(False)
    return s


class FakeServer:
    def __init__(self, world, telemetry_port, input_port, control_port=None, speed=1.0, dt=1 / 60, log=print):
        self.w, self.speed, self.dt, self.log = world, float(speed), dt, log
        self.sel = selectors.DefaultSelector()
        self.tel_lst = listen(telemetry_port)
        self.in_lst = listen(input_port)
        self.ctl_lst = listen(control_port) if control_port else None
        self.ports = (telemetry_port, input_port, control_port)
        self.sel.register(self.tel_lst, selectors.EVENT_READ, "tel_accept")
        self.sel.register(self.in_lst, selectors.EVENT_READ, "in_accept")
        if self.ctl_lst:
            self.sel.register(self.ctl_lst, selectors.EVENT_READ, "ctl_accept")
        self.tel = None  # the one telemetry client
        self.tel_q, self.tel_dropped = collections.deque(), 0
        self.inputs, self.ctls, self.next_id = [], [], 0
        self.running, self._rebase = True, False
        self.flags = set()  # from signal handlers
        world._emit = self.emit
        world.dt = dt
        world.inputs.log = log

    # telemetry
    def emit(self, m):
        if self.tel is None:
            return  # like the plugin: nothing is queued without a client
        if m.get("t") == "frame":
            m["dropped"] = self.tel_dropped
        self.tel_q.append(dumps(m))
        if len(self.tel_q) > TEL_QUEUE:
            self.tel_q.popleft()
            self.tel_dropped += 1

    def _accept(self, lst, kind):
        try:
            s, _ = lst.accept()
        except OSError:
            return None
        s.setblocking(False)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.next_id += 1
        return Conn(s, kind, self.next_id)

    def _close(self, c):
        with contextlib.suppress(OSError, KeyError, ValueError):
            self.sel.unregister(c.sock)
        c.sock.close()
        c.dead = True
        if c.kind == "tel":
            self.tel = None
            self.tel_q.clear()
            self.sel.register(self.tel_lst, selectors.EVENT_READ, "tel_accept")  # serve the next client
        elif c.kind == "in":
            self.inputs.remove(c)
            self.w.inputs.lost_client(c.id)
            self.w.inputs.want_recs = any(x.sub for x in self.inputs)
        else:
            self.ctls.remove(c)

    def _send(self, c, data):
        c.out += data
        self._flush(c)

    def _flush(self, c):
        if c.dead or not c.out:
            return
        try:
            n = c.sock.send(c.out)
            del c.out[:n]
        except BlockingIOError:
            pass
        except OSError:
            self._close(c)

    def _read(self, c):
        try:
            data = c.sock.recv(65536)
        except BlockingIOError:
            return []
        except OSError:
            data = b""
        if not data:
            self._close(c)
            return []
        c.inbuf += data
        lines = []
        while b"\n" in c.inbuf:
            line, c.inbuf = c.inbuf.split(b"\n", 1)
            if len(line) > MAX_LINE:
                self._close(c)
                return []
            lines.append(line)
        if len(c.inbuf) > MAX_LINE:
            self._close(c)
        return lines

    def _on_event(self, key):
        what = key.data
        if what == "tel_accept":
            c = self._accept(self.tel_lst, "tel")
            if c is None:
                return
            self.sel.unregister(self.tel_lst)  # one client at a time; others wait in the backlog
            self.tel, self.tel_dropped = c, 0
            self.tel_q.clear()
            self.sel.register(c.sock, selectors.EVENT_READ, c)
            self.tel_q.extend([dumps(self.w.hello), *(dumps(m) for m in self.w.configs)])
        elif what == "in_accept":
            c = self._accept(self.in_lst, "in")
            if c is None:
                return
            if len(self.inputs) >= MAX_CLIENTS:
                c.sock.close()
                return
            self.inputs.append(c)
            self.sel.register(c.sock, selectors.EVENT_READ, c)
        elif what == "ctl_accept":
            c = self._accept(self.ctl_lst, "ctl")
            if c is not None:
                self.ctls.append(c)
                self.sel.register(c.sock, selectors.EVENT_READ, c)
        else:
            c = what
            lines = self._read(c)
            if c.kind == "tel":
                return  # the plugin ignores what the client sends
            for line in lines:
                if c.dead:
                    return
                if c.kind == "in":
                    for r in self.w.inputs.handle(c.id, line.decode(errors="replace")):
                        if r == "subscribe":
                            c.sub = True
                            self.w.inputs.want_recs = True
                        else:
                            self._send(c, dumps(r))
                else:
                    self._send(c, dumps(self.control(line)))

    def control(self, line):
        w = self.w
        try:
            o = json.loads(line)
            k = o["cmd"]
        except (ValueError, KeyError, TypeError):
            return {"t": "error", "error": "malformed"}
        if k in ("pause", "unpause"):
            self.set_paused(o.get("value", k == "pause"))
        elif k == "focus":
            self.set_focus(bool(o.get("value", not w.focused)))
        elif k == "pose":
            try:
                w.teleport(float(o["x"]), float(o["z"]), math.radians(float(o.get("yaw_deg", 0.0))),
                           math.radians(float(o.get("hitch_deg", 0.0))))
            except (KeyError, TypeError, ValueError):
                return {"t": "error", "error": "pose needs x, z, yaw_deg[, hitch_deg]"}
        elif k == "speed":
            try:
                self.set_speed(float(o["value"]))
            except (KeyError, TypeError, ValueError):
                return {"t": "error", "error": "speed needs a positive value"}
        elif k == "quit":
            self.running = False
        elif k != "state":
            return {"t": "error", "error": "unknown command"}
        return {"t": "ok", **w.summary(), "speed": self.speed}

    def set_paused(self, on):
        w = self.w
        if bool(on) != w.paused:
            w.paused = bool(on)
            w.inputs.armed = False  # pausing deactivates the device
        self.log(f"fake_server: {'paused' if w.paused else 'running'}")

    def set_focus(self, on):
        self.w.focused = on
        self.log(f"fake_server: focus {'on' if on else 'off (device not polled)'}")

    def set_speed(self, v):
        if not v > 0:
            raise ValueError(v)
        self._rebase = True
        self.speed = v

    def _signals(self):
        for f in list(self.flags):
            self.flags.discard(f)
            if f == "pause":
                self.set_paused(not self.w.paused)
            elif f == "focus":
                self.set_focus(not self.w.focused)

    def install_signals(self):
        signal.signal(signal.SIGUSR1, lambda *_: self.flags.add("pause"))
        signal.signal(signal.SIGUSR2, lambda *_: self.flags.add("focus"))
        signal.signal(signal.SIGTERM, lambda *_: setattr(self, "running", False))

    def serve(self):
        w, dt = self.w, self.dt
        wall0, sim0 = time.monotonic(), w.t
        while self.running:
            if self._rebase:
                wall0, sim0, self._rebase = time.monotonic(), w.t, False
            self._signals()
            target = sim0 + (time.monotonic() - wall0) * self.speed
            n = 0
            while w.t + dt / 2 <= target and n < 20:
                w.step(dt)
                n += 1
                self._publish()
            if target - w.t > 0.25 * self.speed:  # cannot keep up: run late rather than burst (the game stalls too)
                wall0, sim0 = time.monotonic(), w.t
            wait = max(0.0, (w.t + dt - target) / self.speed)
            for key, _ in self.sel.select(min(wait, 0.02)):
                self._on_event(key)
            self._publish()
        self.close()

    def _publish(self):
        recs, self.w.inputs.recs = self.w.inputs.recs, []
        if recs:
            data = b"".join(dumps(r) for r in recs)
            for c in list(self.inputs):
                if c.sub:
                    self._send(c, data)
        for c in list(self.inputs) + list(self.ctls):
            self._flush(c)
        if self.tel is not None and (self.tel_q or self.tel.out):
            c = self.tel
            if len(c.out) < 1 << 20:
                c.out += b"".join(self.tel_q)
                self.tel_q.clear()
            self._flush(c)

    def close(self):
        for c in [self.tel, *self.inputs, *self.ctls]:
            if c is not None and not c.dead:
                with contextlib.suppress(OSError, KeyError, ValueError):
                    c.sock.close()
        for s in (self.tel_lst, self.in_lst, self.ctl_lst):
            if s is not None:
                with contextlib.suppress(OSError, KeyError, ValueError):
                    s.close()
        self.sel.close()


# ---- CLI -------------------------------------------------------------------------
def ctl(argv):
    ap = argparse.ArgumentParser(prog="python -m deploy.fake_server ctl", description="control a running fake_server")
    ap.add_argument("command", choices=("state", "pause", "unpause", "focus", "pose", "speed", "quit"))
    ap.add_argument("value", nargs="?", help="focus: on|off; pose: x,z,yaw_deg[,hitch_deg]; speed: factor")
    ap.add_argument("--control-port", type=int, default=None, help="default: CDL_CONTROL_PORT / CDL_PORT_BASE + 9")
    a = ap.parse_args(argv)
    msg = {"cmd": a.command}
    if a.command == "focus":
        if a.value not in ("on", "off", None):
            ap.error("focus takes on or off")
        if a.value:
            msg["value"] = a.value == "on"
    elif a.command == "pose":
        v = _floats(a.value or "", 3, 4, "pose")
        msg |= {"x": v[0], "z": v[1], "yaw_deg": v[2], "hitch_deg": v[3] if len(v) > 3 else 0.0}
    elif a.command == "speed":
        msg["value"] = float(a.value)
    port = a.control_port or ports.control_port()
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=2) as s:
            s.sendall(dumps(msg))
            print(s.makefile("rb").readline().decode().strip())
    except OSError as e:
        print(f"error: no fake_server control on 127.0.0.1:{port} ({e})", file=sys.stderr)
        return 1
    return 0


def build_parser():
    ap = argparse.ArgumentParser(prog="python -m deploy.fake_server", description=__doc__.split("\n")[0])
    ap.add_argument("--telemetry-port", type=int, default=None, help="default: CDL_TELEMETRY_PORT / CDL_PORT_BASE / 45890")
    ap.add_argument("--input-port", type=int, default=None, help="default: CDL_INPUT_PORT / CDL_PORT_BASE + 1 / 45891")
    ap.add_argument("--control-port", type=int, default=None,
                    help="default: CDL_CONTROL_PORT, else telemetry port + 9; 0 = none")
    ap.add_argument("--rig", type=Path, help="scenario YAML whose rig sets the geometry (default: --scenario-start, "
                                              "else scenarios/alley_dock_v1_vnl56.yaml)")
    ap.add_argument("--pose", help="start pose in WORLD coords: x,z,yaw_deg[,hitch_deg] (tractor rear axle); "
                                   "wins over the --scenario-start pose")
    ap.add_argument("--scenario-start", type=Path, help="place the rig at this (virtual) scenario's start")
    ap.add_argument("--at", help="with --scenario-start: start anywhere, sx,sz,yaw_deg[,hitch_deg] in the scenario frame")
    ap.add_argument("--speed", type=float, default=1.0, help="game time per wall second (batch tests: 2-8)")
    ap.add_argument("--steer-model", choices=("rate", "position"), default="rate",
                    help="rate: ATS as measured (deploy default); position: analog axis like deploy.fake_ats")
    ap.add_argument("--shift-mode", choices=("updown", "direct"), default="updown")
    ap.add_argument("--steer-rate", type=float, default=0.625,
                    help="effective steering per s at |u| = 1 (rate model). 0.625 = ATS: steer_rate_p99 0.436 rad/s /"
                         " max_steer 0.698 in data/calibration/vnl56_dry53f_fit.json, and the p99 slew of the ATS"
                         " expert runs (2026-11-26/30); was 0.47, which made the fake's command-to-steering lag"
                         " 0.85-0.9 s against 0.45-0.7 s in ATS")
    ap.add_argument("--creep", type=float, default=0.3, help="idle creep m/s (ASSUMPTION)")
    ap.add_argument("--paused", action="store_true", help="start paused")
    ap.add_argument("--quiet", action="store_true")
    return ap


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "ctl":
        return ctl(argv[1:])
    a = build_parser().parse_args(argv)
    log = (lambda *_: None) if a.quiet else (lambda *m: print(*m, flush=True))
    if a.at and not a.scenario_start:
        sys.exit("--at needs --scenario-start")
    if a.pose and a.at:
        sys.exit("use --pose (world) or --at (scenario frame), not both")
    spec_path = a.scenario_start or a.rig or DEFAULT_RIG
    spec = yaml.safe_load(Path(spec_path).read_text())
    rig_spec = yaml.safe_load(Path(a.rig).read_text()) if a.rig else spec
    x, z, yaw, hitch = start_pose(a, spec)
    tp = a.telemetry_port or ports.telemetry_port()
    ip = a.input_port or ports.input_port()
    cp = a.control_port if a.control_port is not None else (
        int(os.environ["CDL_CONTROL_PORT"]) if os.environ.get("CDL_CONTROL_PORT") else tp + 9)
    if tp in (45890,) or ip in (45891,):
        log("fake_server: WARNING using the real game's ports; this fails (as it should) while ATS is running")
    world = GameWorld(x, z, yaw, hitch, rig_geometry(rig_spec), a.steer_model, a.shift_mode, a.steer_rate, a.creep)
    world.paused = a.paused
    try:
        srv = FakeServer(world, tp, ip, cp or None, a.speed, log=log)
    except OSError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    srv.install_signals()
    hub = tp + 2
    env = f"CDL_PORT_BASE={tp}" if ip == tp + 1 and cp in (0, tp + 9) else \
        f"CDL_TELEMETRY_PORT={tp} CDL_INPUT_PORT={ip}" + (f" CDL_CONTROL_PORT={cp}" if cp else "")
    log(f"fake_server: telemetry {tp}, input {ip}, control {cp or 'off'}, hub would be {hub}; speed x{a.speed}; "
        f"rig L1 {world.geom['L1']} h {world.geom['hitch_offset']} L2 {world.geom['L2']}; start x {x:.2f} z {z:.2f} "
        f"yaw {math.degrees(yaw):.1f} hitch {math.degrees(hitch):.1f} deg; steering {a.steer_model}, shift {a.shift_mode}")
    log(f"fake_server: point the tools here with:  export {env}")
    try:
        srv.serve()
    except KeyboardInterrupt:
        srv.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
