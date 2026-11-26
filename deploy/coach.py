"""Coached run on the virtual dock: executed = lam * expert + (1 - lam) * human, through deploy.blend (rate
limits, stale-expert release, direction tags with a fade, never a step, on every gear change).

    python -m deploy.coach --scenario scenarios/alley_dock_v1_virtual_<stamp>.yaml --expert data/models/deploy/expert.ts \\
        --human sim --theta 0.3 --coach rbf --attempts 5 --yard-confirmed

Human: "sim" = rl.learner.model.Learner (expert + skill-dependent noise and wrong-way steering) with true skill
--theta; "keys" = macOS key state of --keys (default j,l: steer left/right, keyboard-like ramp), read globally
so it works while ATS has focus (Terminal needs Input Monitoring permission; unbind those keys in ATS).
The game's own keyboard steering cannot be read while the plugin claims steering.
lam: --lam constant, or --coach rbf (fades 0.8 -> 0 over the attempts), mia (smallest lam keeping executed
within --mia-tol of the expert), or an rl.export coach .ts (theta from --theta-estimate; the recursive belief
of deploy.belief needs fitted pilot likelihoods and is not wired here yet).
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


MAC_KEYCODES = {"a": 0, "s": 1, "d": 2, "j": 38, "k": 40, "l": 37, "left": 123, "right": 124}


class KeysHuman:
    """Keyboard-like steering from the global key state (macOS). Hold left/right: ramps at `rate`, centres at
    `centre` per second when released."""

    def __init__(self, left="j", right="l", rate=0.6, centre=1.2, probe=None):
        if probe is None:
            lib = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices")
            f = lib.CGEventSourceKeyState
            f.argtypes, f.restype = [ctypes.c_int32, ctypes.c_uint16], ctypes.c_bool
            probe = lambda code: bool(f(1, code))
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


def main(argv=None, show=print, expert_fn=None, human=None):
    ap = argparse.ArgumentParser(prog="python -m deploy.coach", description=__doc__.split("\n")[0])
    add_args(ap)
    ap.add_argument("--expert", default="planner")
    ap.add_argument("--human", choices=("sim", "keys"), default="sim")
    ap.add_argument("--theta", type=float, default=0.3, help="true skill of the simulated learner")
    ap.add_argument("--keys", default="j,l", help="left,right keys for --human keys")
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--coach", help="rbf, mia, or a coach .ts from rl.export")
    ap.add_argument("--mia-tol", type=float, default=0.2)
    ap.add_argument("--theta-estimate", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    if human is None:
        human = SimHuman(a.theta, a.seed) if a.human == "sim" else KeysHuman(*a.keys.split(","))
    d, spec, world = setup(a, show)
    out = a.out / f"coach_{time.strftime('%Y%m%d_%H%M%S')}"
    policy = CoachSteer(None, human, lam_source(a))
    runner, code = None, 0
    try:
        d.arm()
        runner = DockRunner(d, spec, policy, out, a.reset, a.attempts, a.max_steer, show,
                            slot_file=world.slot_file if world else None, rules=a.rules)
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
    summary = {"scenario": spec["name"], "expert": a.expert, "human": a.human, "theta": a.theta,
               "coach": a.coach or f"constant {a.lam}", "results": runner.results if runner else []}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    show(f"saved in {out}")
    return code


if __name__ == "__main__":
    sys.exit(main())
