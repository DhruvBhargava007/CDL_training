"""In-process stand-in for ATS with both plugins, for tests and dry runs (`--sim` on the runners).

Plant: lofisim kinematics (one env), steered by the game-side input steering, which follows the command through
the plugin slew limit and a game-like effective-steering ramp. Longitudinal model, gears, parking brake toggle,
pause, quicksave / quickload (frame gap, paused frames, timer_restart, device deactivation) are ASSUMPTIONS
meant to exercise the deploy code, not to match ATS.

FakeATS.inputs speaks the InputClient subset the deploy code uses; FakeATS.tel is a deploy.ats_driver.Telemetry
fed with plugin-format frames; FakeATS.clock / sleep run a simulated clock (sleep advances the world).
"""
import copy
import dataclasses
import math
import tempfile
from pathlib import Path

import torch

from lofisim import kinematics as K

from .ats_driver import Telemetry
from .input_client import BUTTONS, InputError

STALE = 0.2


class FakeInputs:
    def __init__(self, world):
        self.w = world
        self.armed, self.steer_claim, self.max_pedal = False, True, 0.5
        self.errors = []
        self.human = self.expert = self.lam = 0.0
        self.ped = [0.0, 0.0]
        self.t_h = self.t_p0 = self.t_p1 = -1e9
        self.t_any = -1e9
        self.pressed = []  # (time, name) log of presses the game registered
        self.park_requests = 0
        # button faults seen in ATS (2026-11-25), for tests: a press while a pulse is held is refused "busy";
        # `drop` accepted presses are ignored by the game; `busy` more presses are refused outright.
        self.pulse, self.held, self.drop, self.busy = 0.12, {}, 0, 0
        self.refused, self.dropped = [], []
        # the plugin stays "releasing" for a few frames after a disarm (seen in ATS 2026-11-26)
        self.release_s, self.release_until = 0.0, -1e9

    # protocol subset
    def arm(self, route="semantical", invert=False, slew=None, steer=True, max_pedal=None, pulse_ms=None,
            repeat=None):
        if self.armed or self.w.t < self.release_until:
            raise InputError("already armed or releasing")
        if self.w.paused or self.w.loading is not None:
            raise InputError("game is not polling this device")
        self.armed, self.steer_claim = True, steer
        self.max_pedal = 0.5 if max_pedal is None else max_pedal
        self.t_h = self.t_any = self.w.t
        self.human, self.ped = 0.0, [0.0, 0.0]

    def disarm(self):
        self.armed = False
        self.release_until = self.w.t + self.release_s
        self.ped = [0.0, 0.0]
        self.held = {}  # all-release
        return self.status()

    def held_now(self):
        return [n for n, t in self.held.items() if self.w.t < t]

    def live(self, human=None, expert=None, lam=None, aforward=None, abackward=None):
        if not self.armed:
            self.errors.append({"t": "error", "error": "not armed by this client"})
            return
        t = self.w.t
        self.t_any = t
        if human is not None:
            self.human, self.t_h = max(-1.0, min(1.0, human)), t
        if expert is not None:
            self.expert, self.lam = expert, lam
        if aforward is not None:
            self.ped[0], self.t_p0 = min(max(aforward, 0.0), self.max_pedal), t
        if abackward is not None:
            self.ped[1], self.t_p1 = min(max(abackward, 0.0), self.max_pedal), t

    def press(self, name, ms=None):
        if name not in BUTTONS:
            raise InputError("unknown button")
        if not self.armed:
            raise InputError("buttons need an armed semantical session")
        if self.busy > 0 or self.held_now():
            self.busy = max(self.busy - 1, 0)
            self.refused.append((self.w.t, name))
            raise InputError("busy")
        self.held[name] = self.w.t + (self.pulse if ms is None else ms / 1e3)
        if self.drop > 0:
            self.drop -= 1
            self.dropped.append((self.w.t, name))
            return
        self.pressed.append((self.w.t, name))
        self.w.button(name)

    def park(self):
        self.park_requests += 1
        return self.status()

    def release(self, name="pedals"):
        self.ped = [0.0, 0.0]

    def close(self):
        self.armed = False
        self.held = {}

    def ping(self):
        self.t_any = self.w.t

    def subscribe(self):
        return self.status()

    def status(self):
        return {"t": "status", "state": "armed" if self.armed else "releasing" if self.w.t < self.release_until else "disarmed", "inputs": 17, "park": "idle"}

    def drain(self):
        out, self.errors = self.errors, []
        return out

    # game side
    def effective(self):
        t = self.w.t
        if not self.armed or t - self.t_h > STALE:
            if self.armed and t - self.t_h > STALE:
                self.armed = False  # plugin watchdog
            return None, 0.0, 0.0
        thr = self.ped[0] if t - self.t_p0 <= STALE else 0.0
        brk = self.ped[1] if t - self.t_p1 <= STALE else 0.0
        return self.human, thr, brk


class FakeATS:
    def __init__(self, x=120.0, z=-40.0, yaw=0.4, hitch=0.0, L1=6.3, hitch_offset=0.12, L2=12.2, max_steer=0.698,
                 creep=0.3, dt=1 / 60, load_time=(1.0, 1.0), seed=0):
        self.t, self.dt, self.wall0 = 1000.0, dt, 1.8e9
        self.creep, self.load_time = creep, load_time
        one = lambda v: torch.tensor([float(v)])
        self.p = K.Params(L1=one(L1), hitch_offset=one(hitch_offset), L2=one(L2), max_steer=one(max_steer),
                          steer_rate=one(50.0), creep_rev=one(1), creep_fwd=one(1), speed_tau=one(dt),
                          accel_max=one(1e3), shift_delay=one(0))
        self.state = torch.tensor([[x, z, yaw, hitch, 0.0, 0.0]])
        self.gear, self.parking, self.paused = 1, True, False
        self.steer_in = self.steer_eff = 0.0
        self.loading, self.snapshot, self.timer_restart = None, None, False
        self.seq, self.sim_us = 0, 0
        self.slot_file = Path(tempfile.mkdtemp(prefix="cdl_fake_ats_")) / "quickslot.json"
        self.inputs = FakeInputs(self)
        self.tel = Telemetry(clock=self.clock)
        self.tel.feed({"t": "hello", "game_name": "Fake ATS 1.62.2.2s", "plugin_version": "fake",
                       "telemetry_game_version": "1.18", "unavailable": []})
        for m in self.configs(L1, hitch_offset, L2):
            self.tel.feed(m)
        self.frame()

    @staticmethod
    def configs(L1, h, L2):
        """Truck origin at the rear axle, trailer origin at its axle (rig_params gives L1, h, L2 back)."""
        truck = {f"wheel.position[{i}]": [s * 1.0, 0.5, z] for i, (s, z) in enumerate(
            ((-1, -L1), (1, -L1), (-1, 0.0), (1, 0.0)))}
        truck |= {f"wheel.steerable[{i}]": i < 2 for i in range(4)} | {"hook.position": [0.0, 1.0, -h]}
        trailer = {"wheel.position[0]": [-1.0, 0.5, 0.0], "wheel.position[1]": [1.0, 0.5, 0.0],
                   "wheel.steerable[0]": False, "wheel.steerable[1]": False, "hook.position": [0.0, 1.0, -L2]}
        return [{"t": "config", "id": "truck", "attrs": truck}, {"t": "config", "id": "trailer.0", "attrs": trailer}]

    def clock(self):
        return self.t

    def wall_us(self):
        return int((self.wall0 + self.t) * 1e6)

    def driver(self, cfg=None, show=print):
        from .ats_driver import Driver, DriverConfig
        return Driver(self.inputs, self.tel, dataclasses.replace(cfg or DriverConfig(), steer_mode="position", shift_mode="direct"), clock=self.clock, sleep=self.sleep, show=show,
                      wall_us=self.wall_us)

    def sleep(self, s):
        end = self.t + max(s, 0.0)
        while self.t + 1e-9 < end:
            self.step(min(self.dt, end - self.t) if end - self.t > 1e-6 else self.dt)

    # world
    def button(self, name):
        v = float(self.state[0, K.V])
        if name == "parkingbrake":
            self.parking = not self.parking
        elif name in ("gearreverse", "geardrive", "gear0") and abs(v) < 0.3:
            self.gear = {"gearreverse": -1, "geardrive": 1, "gear0": 0}[name]
        elif name in ("gearup", "geardown") and abs(v) < 0.3:  # real automatic selector: R <- N -> D
            self.gear = max(-1, min(1, self.gear + (1 if name == "gearup" else -1)))
        elif name == "quicksave":
            self.snapshot = (self.state.clone(), self.gear, self.parking)
        elif name == "quickload" and self.snapshot is not None:
            self.loading = self.t
            self.inputs.armed = False  # device deactivated
        elif name == "pause":
            self.paused = not self.paused
            self.inputs.armed = False

    def step(self, dt):
        self.t += dt
        if self.loading is not None:
            gap, paused = self.load_time
            el = self.t - self.loading
            if el < gap:
                return  # no frames while loading
            if el < gap + paused:
                self.paused = True
            else:
                st, self.gear, self.parking = copy.deepcopy(self.snapshot)
                self.state = st.clone()
                self.paused, self.loading, self.timer_restart = False, None, True
                self.steer_in = self.steer_eff = float(st[0, K.STEER] / self.p.max_steer)
        if not self.paused:
            self.physics(dt)
            self.sim_us += int(dt * 1e6)
        self.frame()
        self.timer_restart = False

    def physics(self, dt):
        human, thr, brk = self.inputs.effective()
        target = 0.0 if human is None else human  # keyboard released when the plugin is silent
        self.steer_in += max(min(target - self.steer_in, 4.0 * dt), -4.0 * dt)  # plugin slew
        self.steer_eff += max(min(self.steer_in - self.steer_eff, 2.0 * dt), -2.0 * dt)  # game filter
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

    def frame(self):
        s = self.state[0]
        ax = K.trailer_axle(self.state, self.p)[0]
        y2 = float(K.trailer_yaw(self.state)[0])
        thr, brk = self.inputs.ped if self.inputs.armed else (0.0, 0.0)
        self.seq += 1
        ch = {"truck.world.placement": [float(s[K.X]), 0.0, float(s[K.Z]), float(s[K.YAW]), 0.0, 0.0],
              "trailer.world.placement": [float(ax[0]), 0.0, float(ax[1]), y2, 0.0, 0.0],
              "truck.speed": float(s[K.V]), "truck.engine.gear": self.gear, "truck.displayed.gear": self.gear,
              "truck.brake.parking": self.parking, "truck.input.steering": self.steer_in,
              "truck.effective.steering": self.steer_eff, "truck.input.throttle": thr, "truck.input.brake": brk,
              "trailer.connected": True}
        self.tel.feed({"t": "frame", "seq": self.seq, "wall_us": self.wall_us(),
                       "sim_us": self.sim_us, "paused_sim_us": self.sim_us, "timer_restart": self.timer_restart,
                       "paused": self.paused, "dropped": 0, "ch": ch})
