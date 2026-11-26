"""Drive-back reset: bring the rig to a target pose with forward / reverse legs at creep speed (<= 1 m/s).

Used instead of quickload (CLAUDE.md "Reset mechanism") for the start of every attempt (target C0) and for
rescues (target: the pose recorded when the checkpoint was crossed). The target is the TRAILER pose: trailer-axle
position and trailer yaw, with the rig straight (hitch ~ 0). A checkpoint crossed mid-swing (C1, C2) is reached
straightened; INTERFACES.md's "returns to the previous checkpoint snapshot/pose" is approximate in ATS.

Maneuver (multi-point, like a driver repositioning): the line L runs through the target trailer axle along the
target trailer heading d.
  forward leg: pure pursuit of the tractor onto L, heading d; the trailer straightens behind it. Turning radius
               >= turn_k * L2 so the trailer cannot fold up going forward.
  reverse leg: lofisim.planner's reverse field (the docking controller) with a virtual "box" on L, so the trailer
               axle is backed onto L, heading d.
  approach "forward" (+1): the last leg is forward and ends at the target; reverse legs back up `runup` m along L
               first. approach "reverse" (-1): the last leg is reverse and ends at the target; forward legs pull
               up `runup` m past it first.
A leg also ends when the way ahead (forward) or behind the trailer (reverse) leaves the yard, or when reversing
folds the hitch past rev_hitch. After a stop, if the last leg is of the final kind and the pose is within
tolerance, it is done; otherwise the other direction follows, up to max_legs legs.
plan() simulates every (approach, runup) candidate in lofisim (batched kinematics, same controllers) and picks the
feasible one with the fewest legs, then the shortest time. reposition() executes it on the truck through the
existing Driver (rate steering, up/down shifting, every safety check) and re-checks the tolerance live.
"""
import math
from dataclasses import dataclass, field
from types import SimpleNamespace

import torch

from lofisim import kinematics as K
from lofisim import planner as LP
from lofisim import scenario as S

from .ats_driver import Abort


@dataclass(frozen=True)
class RepositionConfig:
    pos_tol: float = 1.0  # m, trailer axle
    yaw_tol: float = math.radians(5)  # trailer heading
    hitch_tol: float = math.radians(5)  # |hitch - target hitch (0)|
    speed: float = 0.8  # m/s, capped at 1.0
    slow: float = 0.4  # m/s within slow_dist of a leg's goal
    slow_dist: float = 3.0
    runups: tuple = (22.0, 16.0, 10.0)  # m along L before the final leg
    approaches: tuple = (1, -1)  # +1 final leg forward, -1 final leg reverse
    max_legs: int = 8
    lookahead: float = 10.0  # m, forward pure pursuit
    turn_k: float = 1.4  # forward turning radius >= turn_k * L2
    rev_hitch: float = 0.9  # rad: stop reversing and pull forward
    yard_clear: float = 2.0  # m kept inside the yard polygon ahead of the nose / behind the trailer
    coast: float = 0.15  # m: stop this early (the stop itself rolls on)
    mix: float = 0.6  # forward: aim the tractor across L by mix * trailer offset, so the trailer is pulled onto L
    mix_max: float = 3.0  # m
    straight: tuple = (0.5, 0.08, 0.08)  # lateral m, yaw, hitch rad: a run-up leg goes on until this straight
    extra: float = 12.0  # m: ... but at most this far past its goal
    timeout: float = 900.0  # s of driving for one reposition
    plan_dt: float = 0.1


@dataclass
class Target:
    """Trailer-axle point (scenario frame) and trailer heading; rig straight."""
    x: float
    z: float
    yaw: float
    name: str = ""
    hitch: float = 0.0  # always straight for now
    source: dict = field(default_factory=dict)

    @classmethod
    def from_tractor(cls, x, z, yaw, hitch, params, name=""):
        st = torch.tensor([[x, z, yaw, hitch, 0.0, 0.0]])
        ax = K.trailer_axle(st, params)[0].tolist()
        return cls(ax[0], ax[1], float(K.wrap(torch.tensor(yaw + hitch))), name,
                   source={"tractor": [x, z, yaw, hitch]})

    @classmethod
    def start(cls, spec, params):
        s = spec["start"]
        return cls.from_tractor(*s["tractor_rear_axle"], s["tractor_yaw"], s.get("hitch", 0.0), params, "C0")


def errors(state, params, tgt: Target):
    """dict of (B,): pos (m), yaw, hitch (rad, signed), along (trailer axle along d from the target), lateral."""
    ax = K.trailer_axle(state, params)
    d = K.fwd(torch.tensor(tgt.yaw))
    lft = K.left(torch.tensor(tgt.yaw))
    rel = ax - torch.tensor([tgt.x, tgt.z])
    return {"pos": rel.norm(dim=-1), "yaw": K.wrap(K.trailer_yaw(state) - tgt.yaw),
            "hitch": K.wrap(state[:, K.HITCH] - tgt.hitch), "along": rel @ d, "lateral": rel @ lft}


def within(err, cfg):
    return (err["pos"] <= cfg.pos_tol) & (err["yaw"].abs() <= cfg.yaw_tol) & (err["hitch"].abs() <= cfg.hitch_tol)


class Maneuver:
    """Vectorized leg state machine. __call__(state) -> (steer normalized (B,), motion (B,) in -1/0/1).
    status: 0 running, 1 done (in tolerance), 2 gave up (max_legs)."""

    def __init__(self, sc, params, tgt: Target, approach, runup, cfg=RepositionConfig()):
        B = params.L1.shape[0]
        self.sc, self.p, self.t, self.cfg = sc, params, tgt, cfg
        self.approach = torch.as_tensor(approach, dtype=torch.long).expand(B).clone()
        self.runup = torch.as_tensor(runup, dtype=torch.float32).expand(B).clone()
        self.leg = torch.ones(B, dtype=torch.long)  # always start by pulling forward (straightens the rig)
        self.legs = torch.ones(B, dtype=torch.long)
        self.stopping = torch.zeros(B, dtype=torch.bool)
        self.status = torch.zeros(B, dtype=torch.long)
        sp = {**sc.spec, "box": {**sc.spec["box"], "opening_center": [tgt.x, tgt.z], "into_yaw": tgt.yaw + math.pi}}
        self.vsc = S.load_scenario(sp)  # the reverse controller backs the trailer "into" L
        self.d = K.fwd(torch.tensor(tgt.yaw))
        rig = sc.spec["rig"]
        self.nose = params.L1 + rig["tractor"]["front_overhang"] + cfg.yard_clear
        self.tail = params.L2 + rig["trailer"]["rear_overhang"] + cfg.yard_clear

    def goals(self):
        """(forward goal, reverse goal) in `along` metres."""
        f = torch.where(self.approach > 0, 0.0, self.runup)
        r = torch.where(self.approach > 0, -self.runup, 0.0)
        return f, r

    def steer_fwd(self, s, err):
        p, c = self.p, self.cfg
        off = (-c.mix * err["lateral"]).clamp(-c.mix_max, c.mix_max)
        tp = torch.tensor([self.t.x, self.t.z]) + off[:, None] * K.left(torch.tensor(self.t.yaw))
        R = s[:, :2]
        s1 = (R - tp) @ self.d
        Q = tp + (s1 + c.lookahead)[:, None] * self.d
        w = Q - R
        f1, l1 = K.fwd(s[:, K.YAW]), K.left(s[:, K.YAW])
        a = torch.atan2((w * l1).sum(-1), (w * f1).sum(-1))
        dmax = torch.minimum(torch.atan(p.L1 / (c.turn_k * p.L2)), p.max_steer)
        delta = torch.atan(2 * p.L1 * torch.sin(a) / w.norm(dim=-1).clamp(min=1e-3))
        delta = torch.where(a.abs() > math.pi / 2, torch.sign(a) * dmax, delta)
        return (torch.maximum(torch.minimum(delta, dmax), -dmax) / p.max_steer).clamp(-1, 1)

    def steer_rev(self, s):
        B = s.shape[0]
        env = SimpleNamespace(state=s, params=self.p, sc=self.vsc, speed_mode="action",
                              gear=-torch.ones(B, dtype=torch.long),
                              human=SimpleNamespace(positioning=torch.zeros(B, dtype=torch.bool),
                                                    pulling=torch.zeros(B, dtype=torch.bool)))
        return LP.steer(env)

    def blocked(self, s):
        """(forward blocked, reverse blocked): the way ahead / behind leaves the yard."""
        ahead = s[:, :2] + self.nose[:, None] * K.fwd(s[:, K.YAW])
        behind = K.hitch_point(s, self.p) - self.tail[:, None] * K.fwd(K.trailer_yaw(s))
        return ~S.in_polygon(ahead, self.sc.polygon), ~S.in_polygon(behind, self.sc.polygon)

    def __call__(self, s):
        c = self.cfg
        err = errors(s, self.p, self.t)
        gf, gr = self.goals()
        bf, br = self.blocked(s)
        fwd = self.leg > 0
        final = torch.where(self.approach > 0, fwd, ~fwd)
        lat, yaw, hitch = c.straight
        straight = (err["lateral"].abs() < lat) & (err["yaw"].abs() < yaw) & (err["hitch"].abs() < hitch)
        go_on = ~final & ~straight  # a run-up leg is only useful if it ends straight on L
        end_f = ((err["along"] >= gf - c.coast) & ~go_on) | (err["along"] >= gf + c.extra) | bf
        end_r = ((err["along"] <= gr + c.coast) & ~go_on) | (err["along"] <= gr - c.extra) | br | \
            (s[:, K.HITCH].abs() > c.rev_hitch)
        run = self.status == 0
        self.stopping |= run & torch.where(fwd, end_f, end_r)
        still = s[:, K.V].abs() < 0.05
        settle = run & self.stopping & still
        ok = settle & final & within(err, c)
        self.status = torch.where(ok, 1, self.status)
        nxt = settle & ~ok
        self.legs = self.legs + nxt.long()
        self.status = torch.where(nxt & (self.legs > c.max_legs), 2, self.status)
        self.leg = torch.where(nxt, -self.leg, self.leg)
        self.stopping &= ~nxt
        steer = torch.where(self.leg > 0, self.steer_fwd(s, err), self.steer_rev(s))
        motion = torch.where((self.status == 0) & ~self.stopping, self.leg, 0)
        return steer, motion

    def speed(self, s):
        """(B,) creep target: slow near the goal of the current leg."""
        c = self.cfg
        err = errors(s, self.p, self.t)
        gf, gr = self.goals()
        left = torch.where(self.leg > 0, gf - err["along"], err["along"] - gr)
        return torch.where(left < c.slow_dist, c.slow, min(c.speed, 1.0))


def simulate(state0, params, sc, tgt, approach, runup, cfg=RepositionConfig(), seconds=None):
    """Closed-loop lofisim rollout of each candidate (B rows). Returns dict of (B,) tensors."""
    B = approach.shape[0]
    p = K.Params(**{k: v.expand(B).clone() for k, v in vars(params).items()})
    m = Maneuver(sc, p, tgt, approach, runup, cfg)
    s = state0.expand(B, 6).clone()
    dt, t = cfg.plan_dt, torch.zeros(B)
    dist = torch.zeros(B)
    steps = int((seconds or cfg.timeout) / dt)
    for _ in range(steps):
        steer, motion = m(s)
        if bool((m.status != 0).all()):
            break
        v = motion.float() * m.speed(s)
        for _ in range(2):
            n = K.advance(s, v, steer, p, dt / 2)
            dist = dist + (n[:, :2] - s[:, :2]).norm(dim=-1)
            s = n
        t = t + (m.status == 0).float() * dt
    err = errors(s, p, tgt)
    return {"status": m.status, "legs": m.legs, "time": t, "dist": dist, "pos": err["pos"], "yaw": err["yaw"],
            "hitch": err["hitch"], "state": s}


def plan(state0, params, sc, tgt, cfg=RepositionConfig()):
    """Best (approach, runup) from simulated candidates, plus the prediction."""
    cand = [(a, r) for a in cfg.approaches for r in cfg.runups]
    ap = torch.tensor([a for a, _ in cand])
    ru = torch.tensor([r for _, r in cand], dtype=torch.float32)
    o = simulate(state0, params, sc, tgt, ap, ru, cfg)
    ok = o["status"] == 1
    cost = torch.where(ok, o["legs"] * 1000.0 + o["time"], 1e9 + o["pos"] + 10 * o["yaw"].abs())
    i = int(cost.argmin())
    return {"approach": int(ap[i]), "runup": float(ru[i]), "feasible": bool(ok[i]), "legs": int(o["legs"][i]),
            "time_s": float(o["time"][i]), "dist_m": float(o["dist"][i]), "candidates_ok": int(ok.sum())}


def reposition(driver, ctx, tgt: Target, cfg=RepositionConfig(), show=print):
    """Drive the truck to `tgt` (scenario frame). ctx: deploy.dock.DockObs (frame mapping, params, scenario).
    Returns a status dict; never raises for a failed maneuver (status "gave_up" / "timeout"), only for Abort."""
    d, env = driver, ctx.env
    rate = d.cfg.rate
    every = max(1, round(cfg.plan_dt * rate))
    t0 = d.clock()
    s = ctx.scenario_state(d.state())
    err0 = errors(s, env.params, tgt)
    out = {"target": tgt.name, "status": None, "legs": 0, "plan": None}
    if bool(within(err0, cfg)[0]) and abs(float(s[0, K.V])) < 0.05:
        out.update(status="ok", time_s=0.0, error=_err(err0))
        return out
    tp = d.clock()
    pl = _plan_alive(d, s, env.params, env.sc, tgt, cfg)
    out["plan"], out["plan_s"] = pl, d.clock() - tp
    show(f"  reposition to {tgt.name}: plan {'ok' if pl['feasible'] else 'NOT feasible in sim'} "
         f"({'forward' if pl['approach'] > 0 else 'reverse'} final leg, runup {pl['runup']:.0f} m, {pl['legs']} legs, "
         f"{pl['time_s']:.0f} s)")
    m = Maneuver(env.sc, env.params, tgt, pl["approach"], pl["runup"], cfg)
    steer, motion, speed, k = 0.0, 0, cfg.slow, 0
    while True:
        st = d.state()
        if k % every == 0:
            s = ctx.scenario_state(st)
            sv, mv = m(s)
            steer, motion, speed = float(sv[0]), int(mv[0]), float(m.speed(s)[0])
            if int(m.status[0]) != 0:
                break
        d.tick(steer, motion, speed=speed, extra={"cmd.reposition": motion, "cmd.leg": int(m.legs[0])})
        k += 1
        if d.clock() - t0 > cfg.timeout:
            out["status"] = "timeout"
            break
    d.stop(park=False)
    s = ctx.scenario_state(d.state())
    err = errors(s, env.params, tgt)
    ok = bool(within(err, cfg)[0])
    if out["status"] is None:
        out["status"] = "ok" if ok else "gave_up"
    elif ok:
        out["status"] = "ok"
    out.update(legs=int(m.legs[0]), time_s=d.clock() - t0, drive_s=d.clock() - t0 - out["plan_s"], error=_err(err))
    show(f"  reposition {out['status']}: {out['legs']} legs, {out['drive_s']:.0f} s driving "
         f"(+{out['plan_s']:.1f} s planning), error {out['error']}")
    return out


def _plan_alive(d, s, params, sc, tgt, cfg):
    """plan() takes seconds of CPU: run it beside the driver loop, which keeps the plugin session (200 ms
    watchdog) and the brake alive meanwhile."""
    import threading
    box = {}
    def work():
        try:
            box["plan"] = plan(s, params, sc, tgt, cfg)
        except Exception as e:  # noqa: BLE001 - re-raised below
            box["error"] = e
    th = threading.Thread(target=work, daemon=True)
    th.start()
    while th.is_alive():
        d.tick(d.cmd["cmd.steer"], 0)
    th.join()
    if "error" in box:
        raise box["error"]
    return box["plan"]


def _err(e):
    return {"pos_m": round(float(e["pos"][0]), 3), "yaw_deg": round(math.degrees(float(e["yaw"][0])), 2),
            "hitch_deg": round(math.degrees(float(e["hitch"][0])), 2)}


def require(result):
    if result["status"] != "ok":
        raise Abort(f"drive-back to {result['target']} failed ({result['status']}, error {result.get('error')}); "
                    "drive the rig there by hand or use --reset quickload")
    return result
