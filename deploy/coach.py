"""Coached run on the virtual dock: executed = lam * expert + (1 - lam) * human, through deploy.blend (rate
limits, stale-expert release, direction tags with a fade, never a step, on every gear change).

    python -m deploy.coach --scenario scenarios/alley_dock_v1_virtual_<stamp>.yaml --expert data/models/deploy/expert.ts \\
        --human sim --theta 0.3 --coach rbf --attempts 5 --yard-confirmed

Human: "sim" = rl.learner.model.Learner (expert + skill-dependent noise and wrong-way steering) with true skill
--theta; "keys" = macOS key state of --keys (default j,l: steer left/right, keyboard-like ramp), read globally
so it works while ATS has focus (Terminal needs Input Monitoring permission; unbind those keys in ATS).
The game's own keyboard steering cannot be read while the plugin claims steering.
Direction: --direction auto (default) = the scripted HumanSpeed rule picks reverse / pull-up / stop.
--direction keys = the learner's lever from the 3rd and 4th --keys (e.g. --keys left,right,up,down): hold up =
creep forward (pull-up), hold down = creep in reverse, neither (or both) = brake and hold. The driver stops before
any gear change, shifts R <- N -> D itself and keeps every safety check. After a rescue or a drive-back the keys
are ignored until all are released. --stop-key (e.g. space; unbind it in ATS, where Space may be the parking
brake) = emergency stop. Rescues and drive-backs between attempts stay autopilot; Esc/pause still aborts.
    python -m deploy.coach --scenario <virtual yaml> --expert data/models/deploy/expert.ts --human keys \
        --keys left,right,up,down --direction keys --coach rbf --attempts 3 --yard-confirmed
lam: --lam constant, or --coach rbf (fades 0.8 -> 0 over the attempts), mia (smallest lam keeping executed
within --mia-tol of the expert), or an rl.export coach .ts (theta from --theta-estimate; the recursive belief
of deploy.belief needs fitted pilot likelihoods and is not wired here yet). coach.ts / coach_v2.ts take the
observation and theta; a coach file that declares the "human_steer" key (coach_v3.ts) is also given the learner's
current steering command, the same h that is blended (and that MIA uses).
"""
import argparse
import ctypes
import json
import sys
import time

import torch

from . import blend
from .ats_driver import Abort
from .dock import CONTROL_DT, DockRunner, add_args, load_expert, setup


class SimHuman:
    def __init__(self, theta, seed=0):
        from rl.learner.model import Learner
        self.theta, self.seed = theta, seed
        self.learner = Learner(1, CONTROL_DT, seed=seed)
        self.h = 0.0

    def reset(self):
        self.learner.reset(torch.tensor([self.theta]))
        self.h = 0.0

    def control(self, obs, st, expert):
        d = torch.tensor([st.gear if st.gear else -1])
        self.h = float(self.learner.act(torch.tensor([expert]), torch.tensor([self.theta]), d)[0])

    def tick(self, dt):
        return self.h


# macOS virtual keycodes (HIToolbox Events.h kVK_*)
MAC_KEYCODES = {"a": 0, "s": 1, "d": 2, "w": 13, "i": 34, "j": 38, "k": 40, "l": 37, "space": 49,
                "left": 123, "right": 124, "down": 125, "up": 126}


def mac_key_probe():
    """code -> held, from the global (HID) key state; works while another app has focus."""
    lib = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices")
    f = lib.CGEventSourceKeyState
    f.argtypes, f.restype = [ctypes.c_int32, ctypes.c_uint16], ctypes.c_bool
    return lambda code: bool(f(1, code))


def parse_keys(text, direction="auto"):
    """'left,right[,forward,reverse]' -> list of names; 4 are needed with direction keys. ValueError if not."""
    names = [n.strip().lower() for n in text.split(",")]
    need = 4 if direction == "keys" else 2
    if len(names) not in (2, 4) or len(names) < need:
        raise ValueError(f"--keys needs {'left,right,forward,reverse' if need == 4 else 'left,right'}"
                         f" (got {text!r})")
    bad = [n for n in names if n not in MAC_KEYCODES]
    if bad:
        raise ValueError(f"unknown key {', '.join(bad)}; known: {', '.join(MAC_KEYCODES)}")
    if len(set(names)) != len(names):
        raise ValueError(f"--keys repeats a key ({text!r})")
    return names


class KeysHuman:
    """Keyboard-like steering from the global key state (macOS). Hold left/right: ramps at `rate`, centres at
    `centre` per second when released."""

    def __init__(self, left="j", right="l", rate=0.6, centre=1.2, probe=None):
        probe = probe or mac_key_probe()
        self.probe, self.codes = probe, (MAC_KEYCODES[left], MAC_KEYCODES[right])
        self.rate, self.centre, self.h = rate, centre, 0.0

    def reset(self):
        self.h = 0.0

    def control(self, obs, st, expert):
        pass

    def tick(self, dt):
        lft, rgt = (self.probe(c) for c in self.codes)
        d = (1 if lft else 0) - (1 if rgt else 0)
        if d:
            self.h = max(-1.0, min(1.0, self.h + d * self.rate * dt))
        else:
            self.h = max(0.0, self.h - self.centre * dt) if self.h > 0 else min(0.0, self.h + self.centre * dt)
        return self.h


class KeysDirection:
    """The learner's direction lever from the global key state. want(st, auto) -> +1 while only `forward` is held,
    -1 while only `reverse` is held, else 0 (the driver brakes and holds). The driver does the rest: it stops
    before a gear change, shifts at a standstill and keeps its speed cap. After reset() the keys are ignored
    until all are released, so a key held through a rescue or a drive-back does not move the truck at once.
    `stop`: optional emergency-stop key, checked by guard(st) (a Driver guard) on every tick."""

    def __init__(self, forward="up", reverse="down", stop=None, probe=None):
        self.probe = probe or mac_key_probe()
        self.codes = (MAC_KEYCODES[forward], MAC_KEYCODES[reverse])
        self.stop_code = None if stop is None else MAC_KEYCODES[stop]
        self.stop_name = stop
        self.ready, self.last = False, 0

    def reset(self):
        self.ready, self.last = False, 0

    def want(self, st=None, auto=0):
        fwd, rev = (self.probe(c) for c in self.codes)
        if not self.ready:
            self.ready = not (fwd or rev)
            self.last = 0
            return 0
        self.last = (1 if fwd else 0) - (1 if rev else 0)
        return self.last

    def guard(self, st=None):
        if self.stop_code is not None and self.probe(self.stop_code):
            raise Abort(f"emergency stop key ({self.stop_name})")


def lam_source(a):
    if a.coach is None:
        return lambda obs, h, e, attempt, total: a.lam
    if a.coach == "rbf":
        from rl.coach.baselines import rbf_lambda
        return lambda obs, h, e, attempt, total: float(rbf_lambda((attempt - 1) / max(total - 1, 1)))
    if a.coach == "mia":
        from rl.coach.baselines import mia_lambda
        return lambda obs, h, e, attempt, total: float(mia_lambda(torch.tensor([h]), torch.tensor([e]), a.mia_tol)[0])
    from rl.export import Coach
    c = Coach(a.coach)
    if c.needs_human:  # coach v3 declares "human_steer": it reacts to the learner's current command, like MIA
        return lambda obs, h, e, attempt, total: c(obs, a.theta_estimate, h)
    return lambda obs, h, e, attempt, total: c(obs, a.theta_estimate)


class CoachSteer:
    def __init__(self, expert, human, lam_fn, cfg=None):
        self.expert, self.human, self.lam_fn, self.cfg = expert, human, lam_fn, cfg or blend.BlendConfig()
        self.reset()

    def reset(self, attempt=1, total=1):
        self.attempt, self.total = attempt, total
        self.bs, self.e, self.lam, self.tag, self.age = blend.BlendState(), None, None, None, 0.0
        self.human.reset()

    def control(self, obs, st, motion, ctx):
        self.e = float(self.expert(obs))
        self.tag, self.age = st.gear, 0.0  # the direction this command was computed for
        self.human.control(obs, st, self.e)
        self.lam = float(self.lam_fn(obs, self.human.h, self.e, self.attempt, self.total))

    def tick(self, st, dt):
        h = self.human.tick(dt)
        self.age += dt
        out, self.bs = blend.step(self.bs, h, self.e, self.lam, dt, self.cfg, expert_age=self.age - dt,
                                  direction=st.gear, expert_direction=self.tag)
        return out, {"cmd.expert": self.e, "cmd.human": h, "cmd.lam": self.lam, "cmd.lam_eff": self.bs.lam}


def main(argv=None, show=print, expert_fn=None, human=None, direction=None):
    """human / direction: injected sources (tests); otherwise built from --human / --direction."""
    ap = argparse.ArgumentParser(prog="python -m deploy.coach", description=__doc__.split("\n")[0])
    add_args(ap)
    ap.add_argument("--expert", default="planner")
    ap.add_argument("--human", choices=("sim", "keys"), default="sim")
    ap.add_argument("--theta", type=float, default=0.3, help="true skill of the simulated learner")
    ap.add_argument("--keys", default="j,l",
                    help="left,right[,forward,reverse] keys (macOS names: " + ", ".join(MAC_KEYCODES) +
                         "); forward,reverse are needed with --direction keys")
    ap.add_argument("--direction", choices=("auto", "keys"), default="auto",
                    help="auto: the scripted rule picks reverse / pull-up / stop; keys: the learner holds "
                         "forward / reverse (release = stop)")
    ap.add_argument("--stop-key", help="emergency-stop key with --direction keys (e.g. space; unbind it in ATS)")
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--coach", help="rbf, mia, or a coach .ts from rl.export")
    ap.add_argument("--mia-tol", type=float, default=0.2)
    ap.add_argument("--theta-estimate", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    need_keys = (a.human == "keys" and human is None) or (a.direction == "keys" and direction is None)
    try:
        names = parse_keys(a.keys, a.direction) if need_keys else None
        if a.stop_key is not None and (a.stop_key not in MAC_KEYCODES or (names and a.stop_key in names)):
            raise ValueError(f"--stop-key {a.stop_key!r} is unknown or also a driving key")
    except ValueError as e:
        ap.error(str(e))
    if human is None:
        human = SimHuman(a.theta, a.seed) if a.human == "sim" else KeysHuman(*names[:2])
    if direction is None and a.direction == "keys":
        direction = KeysDirection(*names[2:4], stop=a.stop_key)
    d, spec, world = setup(a, show)
    out = a.out / f"coach_{time.strftime('%Y%m%d_%H%M%S')}"
    policy = CoachSteer(None, human, lam_source(a))
    runner, code = None, 0
    if direction is not None and hasattr(direction, "guard"):
        d.guards.append(direction.guard)
    if direction is not None:
        show("direction: hold forward / reverse key to creep, release to stop"
             + (f", {a.stop_key} = emergency stop" if a.stop_key else ""))
    try:
        d.arm()
        runner = DockRunner(d, spec, policy, out, a.reset, a.attempts, a.max_steer, show,
                            slot_file=world.slot_file if world else None, rules=a.rules, direction=direction)
        policy.expert = expert_fn or load_expert(a.expert, runner.ctx)
        runner.run()
    except KeyboardInterrupt:
        d.emergency(Abort("Ctrl-C"))
        code = 1
    except Abort as e:
        d.emergency(e)
        code = 2
    finally:
        d.close()
    out.mkdir(parents=True, exist_ok=True)
    summary = {"scenario": spec["name"], "expert": a.expert, "human": a.human, "direction": "auto" if direction is None else "keys", "theta": a.theta,
               "coach": a.coach or f"constant {a.lam}", "results": runner.results if runner else []}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    show(f"saved in {out}")
    return code


if __name__ == "__main__":
    sys.exit(main())
