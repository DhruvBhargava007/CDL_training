"""Route to the set-up (handoff) pose from anywhere: plan with lofisim.route, drive its Tracker through the Driver.

Used by deploy.dock for the route phase that starts every attempt (C0 = wherever the truck is, C1 = set-up done)
and for rescue drive-backs (--driveback route, the default). Thin wrappers only; lofisim.route is used unchanged:

  plan_route()   lofisim.route.Planner with a wall-clock cap (TimedPlanner) and fallbacks: a coarser search grid
                 (a start facing a wall in a corner can exhaust the fine search), smaller collision margins (a
                 start inside the box or near a wall), a looser hitch limit (a start folded past the planner's
                 max_hitch, e.g. after a hard-hitch rescue).
  plan_alive()   plan_route() in a worker process while the driver keeps ticking (session alive, truck braked)
                 (motion 0), so planning never blocks the 60 Hz loop while the truck moves.
  RouteFollower  one-env Tracker plus what the deploy loop needs: slow-down near a cusp, deviation from the path,
                 stall and fold detection (-> replan), the leg being driven.
  drive_route()  autopilot loop: plan, follow, replan (> max_dev m off the path, stalled, folded, or arrived
                 outside the handoff tolerance), up to max_plans plans. Returns a status dict like
                 deploy.reposition.reposition(); never raises for a failed route, only for Abort.
  publish()      best-effort JSON file with the planned route for ats_bridge.livemap (scenario frame).
  precise_handoff()  precision final approach (cfg.precise, default on; 2026-12-01): the planner first tries a
                 cfg.final_run (20 m) straight finish; on that finish (or when the route ends within 25 m of the
                 goal, near its line) PrecisionApproach takes over: slow forward drive along the goal's heading line
                 with a finite-horizon LQR on lateral offset, tractor yaw and hitch (lqr_schedule: terminal weights
                 make it arrive straight), stopping at the goal instead of a coasting distance early; then straight
                 creep corrections along the line, and if yaw / hitch are still outside cfg.precise_tol (1 deg) one
                 redo: reverse precise_redo_m along the line (trailer-axle pursuit straightens the rig) and approach
                 again. Handoff error (deploy.handoff_stats, in-process fake ATS, 20 random starts in the vnl56
                 yard): p95 0.42-0.67 m / 3.8-4.4 deg / 6.5-7.1 deg before -> see data/runs/expert_v3/handoff.
"""
import json
import math
import os
import time
from dataclasses import dataclass, fields, replace
from pathlib import Path

import torch

from lofisim import kinematics as K
from lofisim.route import PDIR, PS, Planner, RouteConfig, Tracker, handoff_pose, legs

ROOT = Path(__file__).resolve().parents[1]
ROUTE_FILE = Path(os.environ.get("CDL_ROUTE_FILE", ROOT / "data/deploy/live_route.json"))


@dataclass(frozen=True)
class RouteDriveConfig:
    speed: float = 0.8  # m/s along a leg (capped by the driver's creep / speed cap)
    slow: float = 0.4  # m/s within slow_dist of a cusp or the handoff
    slow_dist: float = 3.0
    coast_tau: float = 0.3  # s: stopping distance = |v| * coast_tau + v^2 / (2 decel) (+0.2 m in the tracker)
    decel: float = 1.5  # m/s^2
    max_dev: float = 1.5  # m from the leg's path (tractor rear axle forward, trailer axle reverse): replan
    max_hitch: float = 1.0  # rad while reversing on a route: replan (the planner keeps reverse legs < 0.35)
    stall_s: float = 20.0  # s without 0.3 m of progress along the leg while driving: replan
    max_plans: int = 8
    plan_timeout: float = 15.0  # s of wall clock per planner run (lofisim.route has no time cap)
    margins: tuple = (None, 0.2, 0.05)  # collision margins tried in order (None = RouteConfig's)
    grids: tuple = ((), (("xy_res", 2.0), ("yaw_res", 0.26), ("hitch_res", 0.35)))  # per margin: fine, coarse
    handoff_tol: tuple = (1.5, 0.12, 0.2)  # m, yaw rad, hitch rad from the goal at a stop: else replan
    handoff_retries: int = 2  # replans for a handoff outside the tolerance, then hand off anyway
    timeout: float | None = None  # s: optional hard cap on one plan's driving (None: time_limit() only)
    time_factor: float = 2.0  # time_limit = time_factor * route length / speed + time_margin (per plan)
    time_margin: float = 120.0  # s: stops, gear changes, slow cusps
    control_dt: float = 0.1
    two_stage: bool = True  # far starts in a big yard: deploy.road_route corridor + planner (see plan_route)
    two_stage_far: float = 60.0  # m from the goal
    # precision handoff (PrecisionApproach): plan with a long straight finish, then a dedicated slow final approach
    final_run: float = 20.0  # m of straight finish the planner tries first (RouteConfig.auto_final_run), then 6, 0
    precise: bool = True
    precise_speed: float = 0.35  # m/s on the final approach, slowing to precise_min near the goal
    precise_min: float = 0.12
    precise_tol: tuple = (0.15, 0.0175, 0.0175)  # m, yaw rad, hitch rad: the handoff target (1 deg)
    precise_capture: tuple = (2.5, 0.35, 0.35)  # |lateral| m, |yaw err| rad, |hitch| rad to start it; within 25 m
    precise_q: tuple = (1.0, 1.0, 0.0, 20.0)  # LQR weights: lateral (m), tractor yaw, hitch, trailer heading (rad)
    precise_r: float = 10.0  # LQR weight on curvature (1/m)
    precise_qf: tuple = (100.0, 1000.0, 3000.0)  # terminal weights (finite-horizon schedule); None: steady-state LQR
    precise_corrections: int = 2  # straight back-and-forth runs when it stops outside precise_tol
    precise_redo: int = 1  # yaw / hitch outside precise_tol: reverse along the goal line and approach again
    precise_redo_factor: float = 2.0  # redo only when yaw or hitch exceeds this x precise_tol (2 deg)
    precise_time_cap: float = 150.0  # s of precision driving before handing off as is (no further redo)
    precise_redo_m: float = 20.0  # m backed along the goal line before the repeated approach


class PlanTimeout(RuntimeError):
    pass


class TimedPlanner(Planner):
    """lofisim.route.Planner with a wall-clock deadline (checked once per expanded batch)."""

    def __init__(self, *a, deadline=None, **kw):
        super().__init__(*a, **kw)
        self.deadline = deadline

    def rollout(self, *a, **kw):
        if self.deadline is not None and time.monotonic() > self.deadline:
            raise PlanTimeout
        return super().rollout(*a, **kw)


def time_limit(cfg, length_m):
    """s of driving allowed for a planned route of length_m: time_factor x the time at cfg.speed, plus time_margin,
    capped by cfg.timeout when set (a 370 m road route: 1045 s; a 40 m route: 220 s)."""
    t = cfg.time_factor * max(float(length_m), 0.0) / max(cfg.speed, 0.1) + cfg.time_margin
    return t if cfg.timeout is None else min(t, cfg.timeout)


def big_yard(sc, min_corners=12):
    """A drivable-region yard (roads + lot from ats_map.drivable: concave, many corners), where far starts use the
    two-stage route; the hand-made rectangular / L-shaped yards keep the plain planner."""
    return (not sc.convex) and sc.polygon.shape[0] >= min_corners


def plan_route(sc, params, start, goal=None, steer0=0.0, cfg=RouteDriveConfig(), base=None):
    """start (4,) scenario-frame x, z, yaw, hitch. Returns (path (N, 7) or None, info dict)."""
    base = RouteConfig() if base is None else base
    start = torch.as_tensor(start, dtype=torch.float32).reshape(4)
    h0 = abs(float(K.wrap(start[3:4])[0]))
    tries, info = [], {"tries": []}
    # far from the goal in a big (road + lot) yard: corridor along the roads, the planner only for the turn-around
    # and the lot (deploy.road_route); near starts and failures fall through to the plain planner below
    g = handoff_pose(sc.spec) if goal is None else torch.as_tensor(goal, dtype=torch.float32)
    if cfg.two_stage and big_yard(sc) and float(torch.hypot(*(start[:2] - g[:2]))) >= cfg.two_stage_far:
        from .road_route import plan_two_stage
        t1 = time.monotonic()
        path, two = plan_two_stage(sc, params, start, g, replace(base, time_cap=cfg.plan_timeout),
                                   min_far=cfg.two_stage_far)
        info["tries"].append({"two_stage": two, "s": round(time.monotonic() - t1, 2)})
        if path is not None:
            info.update(margin=base.margin, plan_s=time.monotonic() - t1, rows=int(path.shape[0]),
                        length_m=float(path[-1, PS]), legs=len(_legs(path)), two_stage=two["stages"])
            return path, info
    for m in cfg.margins:
        for grid in cfg.grids:
            c = replace(base, **dict(grid))
            c = c if m is None else replace(c, margin=min(m, base.margin))
            if h0 > c.max_hitch - 0.05:  # folded start: allow it, the route straightens the rig first
                c = replace(c, max_hitch=h0 + 0.15)
            if c not in tries:
                tries.append(c)
    t0 = time.monotonic()
    for c in tries:
        t1 = time.monotonic()
        p = TimedPlanner(sc, params, c, goal=goal, deadline=t1 + cfg.plan_timeout)
        try:
            path = None
            if cfg.final_run and cfg.final_run > p.cfg.auto_final_run:  # a long straight finish first (precision)
                path = p.plan(start, steer0, deadline_s=min(4.0, 0.3 * cfg.plan_timeout), final_run=cfg.final_run)
            if path is None:
                path = p.plan(start, steer0, final_run="auto")  # straight finish first, then without
            why = "ok" if path is not None else "no route"
        except PlanTimeout:
            path, why = None, "timeout"
        info["tries"].append({"margin": c.margin, "xy_res": c.xy_res, "max_hitch": round(c.max_hitch, 3), "result": why,
                              "s": round(time.monotonic() - t1, 2)})
        if path is not None:
            info.update(margin=c.margin, plan_s=time.monotonic() - t0, rows=int(path.shape[0]),
                        length_m=float(path[-1, PS]), legs=len(_legs(path)))
            return path, info
    info["plan_s"] = time.monotonic() - t0
    return None, info


def _legs(path):
    return legs(path)


def _plan_job(job):
    """Worker-process side of plan_alive(): rebuild the scenario and params, plan."""
    spec, prow, start, goal, steer0, cfg = job
    torch.set_num_threads(1)
    from lofisim import scenario as S
    p = K.Params(**{k: torch.tensor([v]) for k, v in prow.items()})
    return plan_route(S.load_scenario(spec), p, torch.tensor(start), None if goal is None else torch.tensor(goal),
                      steer0, cfg)


_POOL = None


def _pool():
    """One spawned worker process, reused (the first plan pays ~2 s of torch import while the driver ticks)."""
    global _POOL
    if _POOL is None:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        _POOL = ProcessPoolExecutor(1, mp_context=mp.get_context("spawn"))
        import atexit
        atexit.register(_POOL.shutdown, wait=False, cancel_futures=True)
    return _POOL


def plan_alive(driver, sc, params, start, goal=None, steer0=0.0, cfg=RouteDriveConfig(), extra=None,
               process=True):
    """plan_route() beside the driver loop, which keeps ticking at its rate (brake held, steering held, motion 0),
    so the plugin's 200 ms input watchdog never fires and the pedals are never released while planning.

    process=True (default): the planner runs in a spawned worker process, so its pure-Python search cannot starve
    the 60 Hz loop through the GIL (a planner thread did: the loop missed the watchdog). If the worker cannot be
    used, falls back to a thread."""
    g0 = handoff_pose(sc.spec) if goal is None else torch.as_tensor(goal, dtype=torch.float32)
    st0 = torch.as_tensor(start, dtype=torch.float32).reshape(1, 4)
    if within(goal_error(st0, g0), (0.05, 0.01, 0.02)):  # already at the goal: no worker (its start-up takes
        # seconds of wall clock, i.e. minutes of a fast simulated clock)
        path = torch.tensor([[*st0[0].tolist(), float(steer0), 1.0, 0.0]])
        return path, {"tries": [{"margin": RouteConfig().margin, "result": "at_goal", "s": 0.0}],
                      "margin": RouteConfig().margin, "plan_s": 0.0, "rows": 1, "length_m": 0.0, "legs": 1}
    fut = None
    if process:
        try:
            prow = {f.name: float(getattr(params, f.name).reshape(-1)[0]) for f in fields(params)}
            g = None if goal is None else torch.as_tensor(goal, dtype=torch.float32).tolist()
            job = (sc.spec, prow, torch.as_tensor(start, dtype=torch.float32).tolist(), g, float(steer0), cfg)
            fut = _pool().submit(_plan_job, job)
        except Exception:  # noqa: BLE001 - no worker process: plan in a thread instead
            fut = None
    if fut is None:
        from concurrent.futures import ThreadPoolExecutor
        ex = ThreadPoolExecutor(1)
        fut = ex.submit(plan_route, sc, params, start, goal, steer0, cfg)
        ex.shutdown(wait=False)
    while not fut.done():
        driver.tick(driver.cmd["cmd.steer"], 0, extra=extra)
    return fut.result()


class RouteFollower:
    """Drives one planned path. update(state (1, 6)) -> dict: steer, dir (-1/0/+1), speed, done, replan (reason
    or None), dev (m), leg, legs, remaining (m to the leg's cusp)."""

    def __init__(self, path, params, cfg=RouteDriveConfig()):
        self.path, self.p, self.cfg = path, params, cfg
        self.tr = Tracker([path], params)
        self.best, self.t_prog, self.t = -1.0, 0.0, 0.0  # t: s of driving on this path (summed control dt)
        self.limit = time_limit(cfg, float(path[-1, PS]))  # s allowed for this path (time_limit)
        self.leg_seen = -1

    @property
    def n_legs(self):
        return len(self.tr.legs[0])

    def coast(self, v):
        return abs(v) * self.cfg.coast_tau + v * v / (2 * self.cfg.decel)

    def deviation(self, state):
        tr = self.tr
        if bool(tr.done[0]):
            return 0.0
        s, e, d = tr.legs[0][tr.leg[0]]
        if d > 0:
            pts, ref = self.path[s:e + 1, :2], state[0, :2]
        else:
            pts, ref = tr.taxle[0][s:e + 1], K.trailer_axle(state, self.p)[0]
        return float((pts - ref).norm(dim=-1).min())

    def update(self, state, dt=None):
        c = self.cfg
        dt = c.control_dt if dt is None else dt
        self.t += dt
        v = float(state[0, K.V])
        steer, dirn, done = self.tr.step(state, torch.tensor([self.coast(v)]))
        out = {"steer": float(steer[0]), "dir": int(dirn[0]), "done": bool(done[0]), "replan": None,
               "leg": self.tr.leg[0], "legs": self.n_legs, "dev": 0.0, "remaining": 0.0, "speed": c.slow}
        if out["done"]:
            out["dir"] = 0
            return out
        _s, e, d = self.tr.legs[0][self.tr.leg[0]]
        arc = float(self.path[e, PS] - self.path[self.tr.idx[0], PS])
        out["remaining"] = arc
        out["speed"] = c.slow if arc < c.slow_dist else c.speed
        out["dev"] = self.deviation(state)
        if self.tr.leg[0] != self.leg_seen:  # a new leg: progress is measured from here
            self.leg_seen, self.best, self.t_prog = self.tr.leg[0], float(self.path[self.tr.idx[0], PS]), self.t
        prog = float(self.path[self.tr.idx[0], PS])
        if prog > self.best + 0.3:
            self.best, self.t_prog = prog, self.t
        if out["dev"] > c.max_dev:
            out["replan"] = f"{out['dev']:.1f} m off the route"
        elif d < 0 and abs(float(state[0, K.HITCH])) > c.max_hitch:
            out["replan"] = "hitch folding on a reverse leg"
        elif self.t - self.t_prog > c.stall_s:
            out["replan"] = "no progress on the leg"
        return out


def lqr_gain(L2, h, q=(1.0, 4.0, 6.0, 0.0), r=40.0, ds=0.1, iters=3000):
    """Steady-state discrete LQR gain (3,) for the forward tractor-trailer linearised about the straight line, per
    metre travelled: x = (lateral y, tractor yaw error psi, hitch phi), control = curvature kappa (1/m):
        y' = psi, psi' = kappa, phi' = -phi / L2 - (1 - h / L2) kappa   (lofisim.kinematics, v = +1, small angles)
    kappa = -gain . x. q = (lateral, tractor yaw, hitch, trailer heading psi + phi) weights: weighting the trailer
    heading lets the controller swing the tractor to straighten the trailer instead of waiting for the ~L2-metre
    natural decay of the hitch."""
    import numpy as np
    A = np.eye(3) + ds * np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, -1.0 / L2]])
    B = ds * np.array([[0.0], [1.0], [-(1.0 - h / L2)]])
    qy, qpsi, qphi, qth = (tuple(q) + (0.0,))[:4]  # qth: trailer heading error psi + phi
    Q = (np.diag([qy, qpsi, qphi]) + qth * np.array([[0.0, 0, 0], [0, 1, 1], [0, 1, 1]])) * ds
    R = np.array([[r * ds]])
    P = Q.copy()
    for _ in range(iters):
        Kg = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
        P = Q + A.T @ P @ (A - B @ Kg)
    return Kg[0]


def lqr_schedule(L2, h, q=(1.0, 1.0, 0.0, 20.0), r=10.0, qf=(400.0, 400.0, 2000.0), ds=0.1, horizon=40.0):
    """Finite-horizon LQR gains (N, 3) indexed by metres to go // ds (same model as lqr_gain), with terminal weights
    qf on (lateral, tractor yaw, hitch) at the goal: the controller plans to arrive straight and on the line
    instead of only converging asymptotically."""
    import numpy as np
    A = np.eye(3) + ds * np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, -1.0 / L2]])
    B = ds * np.array([[0.0], [1.0], [-(1.0 - h / L2)]])
    qy, qpsi, qphi, qth = (tuple(q) + (0.0,))[:4]
    Q = (np.diag([qy, qpsi, qphi]) + qth * np.array([[0.0, 0, 0], [0, 1, 1], [0, 1, 1]])) * ds
    R = np.array([[r * ds]])
    P = np.diag(qf).astype(float)
    out = []
    for _ in range(int(horizon / ds) + 1):
        Kg = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
        out.append(Kg[0].copy())
        P = Q + A.T @ P @ (A - B @ Kg)
    return np.array(out)  # out[k]: gain with k steps (k * ds m) to go


class PrecisionApproach:
    """Final approach to the handoff pose: forward along the goal's heading line at a slow, distance-scheduled speed,
    with an LQR (lqr_gain) on lateral offset, tractor heading error and hitch, stopping at the goal (not a coasting
    distance early). update(state (1, 6)) -> dict steer, dir, speed, done, along (m, < 0 before the goal), lat (m,
    + left of the line). Shared by drive_route (deploy) and deploy.handoff_stats."""

    def __init__(self, goal, params, cfg=RouteDriveConfig()):
        self.g = torch.as_tensor(goal, dtype=torch.float32)
        self.cfg = cfg
        self.L1 = float(params.L1.reshape(-1)[0])
        self.ms = float(params.max_steer.reshape(-1)[0])
        self.f, self.lf = K.fwd(self.g[2]), K.left(self.g[2])
        L2, hh = float(params.L2.reshape(-1)[0]), float(params.hitch_offset.reshape(-1)[0])
        self.gain = lqr_gain(L2, hh, cfg.precise_q, cfg.precise_r)
        self.sched = lqr_schedule(L2, hh, cfg.precise_q, cfg.precise_r, cfg.precise_qf) if cfg.precise_qf else None

    def frame(self, state):
        d = state[0, :2] - self.g[:2]
        along, lat = float(d @ self.f), float(d @ self.lf)
        psi = float(K.wrap(state[0, 2:3] - self.g[2])[0])
        return along, lat, psi, float(state[0, K.HITCH])

    def capturable(self, state):
        along, lat, psi, h = self.frame(state)
        c = self.cfg.precise_capture
        return -25.0 <= along <= 0.3 and abs(lat) <= c[0] and abs(psi) <= c[1] and abs(h) <= c[2]

    def update(self, state, coast=0.0):
        c = self.cfg
        along, lat, psi, h = self.frame(state)
        rem = -along
        out = {"along": along, "lat": lat, "dir": 1, "done": False}
        if rem - coast <= 0.01:
            out.update(steer=0.0, dir=0, speed=0.0, done=True)
            return out
        g = self.gain if self.sched is None else self.sched[min(int(max(rem, 0.0) / 0.1), len(self.sched) - 1)]
        kappa = -(g[0] * lat + g[1] * psi + g[2] * (h - float(self.g[3])))
        kmax = math.tan(self.ms) / self.L1
        kappa = max(-kmax, min(kmax, kappa))
        delta = math.atan(self.L1 * kappa)
        out["steer"] = max(-1.0, min(1.0, delta / self.ms))
        out["speed"] = max(c.precise_min, min(c.precise_speed, 0.25 * rem))
        return out


def back_along_line(driver, ctx, goal, cfg, extra=None):
    """Route (the normal planner and tracker, without the precision step) to a pose precise_redo_m back along the
    goal's heading line, lined up with it, so the next PrecisionApproach starts straight and far enough out."""
    d = driver
    g = torch.as_tensor(goal, dtype=torch.float32)
    pre = g.clone()
    pre[:2] = g[:2] - cfg.precise_redo_m * K.fwd(g[2])
    every = max(1, round(cfg.control_dt * d.cfg.rate))
    s = ctx.scenario_state(d.state())
    c2 = replace(cfg, final_run=0.0, precise=False)
    path, _info = plan_alive(d, ctx.env.sc, ctx.env.params, s[0, :4], pre, float(s[0, K.STEER]), c2,
                             extra={**(extra or {}), "cmd.route": 1})
    if path is None:
        return False
    fol, k, t0 = RouteFollower(path, ctx.env.params, c2), 0, d.clock()
    r = {"steer": 0.0, "dir": 0, "speed": cfg.slow}
    while d.clock() - t0 < fol.limit:
        st = d.state()
        if k % every == 0:
            r = fol.update(ctx.scenario_state(st))
            if r["done"] or r["replan"]:
                break
        d.tick(r["steer"], r["dir"], speed=r["speed"], extra={**(extra or {}), "cmd.route": 1, "cmd.precise": 2})
        k += 1
    d.stop(park=False, extra={**(extra or {}), "cmd.route": 1})
    return True


def precise_handoff(driver, ctx, goal, cfg=RouteDriveConfig(), extra=None, show=print):
    """Drive the PrecisionApproach to the goal, then up to cfg.precise_corrections straight correcting runs
    (forward when short of the goal, reverse when past it); if yaw or hitch is still outside cfg.precise_tol, back
    up along the goal line (precise_redo_m) and approach again (precise_redo times). Returns the final goal_error()."""
    t0 = driver.clock()
    err = _precise_once(driver, ctx, goal, cfg, extra, show)
    for _ in range(cfg.precise_redo):
        f = cfg.precise_redo_factor  # a redo (route back ~20 m + approach) costs minutes: only for clear misses
        if err[1] <= f * cfg.precise_tol[1] and err[2] <= f * cfg.precise_tol[2]:
            break
        if driver.clock() - t0 > cfg.precise_time_cap:
            show(f"  precise handoff: {_err(err)} after {driver.clock() - t0:.0f} s, time cap: handing off")
            break
        show(f"  precise handoff: {_err(err)} -> back {cfg.precise_redo_m:g} m along the line and again")
        if not back_along_line(driver, ctx, goal, cfg, extra):
            break
        err = _precise_once(driver, ctx, goal, cfg, extra, show)
    return err


def _precise_once(driver, ctx, goal, cfg, extra, show):
    d = driver
    every = max(1, round(cfg.control_dt * d.cfg.rate))
    pa = PrecisionApproach(goal, ctx.env.params, cfg)
    s = ctx.scenario_state(d.state())
    if not pa.capturable(s):
        return goal_error(s, goal)
    show(f"  precise handoff: approach from {-pa.frame(s)[0]:.1f} m, lateral {pa.frame(s)[1]:+.2f} m")
    r, k, t0 = {"steer": 0.0, "dir": 0, "speed": cfg.precise_min}, 0, d.clock()
    limit = 60.0 + 4.0 * abs(pa.frame(s)[0]) / max(cfg.precise_min, 0.05)
    while d.clock() - t0 < limit:
        st = d.state()
        if k % every == 0:
            s = ctx.scenario_state(st)
            v = abs(float(s[0, K.V]))
            r = pa.update(s, coast=v * cfg.coast_tau + v * v / (2 * cfg.decel))
            if r["done"]:
                break
        d.tick(r["steer"], r["dir"], speed=r["speed"], extra={**(extra or {}), "cmd.route": 1, "cmd.precise": 1})
        k += 1
    d.stop(park=False, extra={**(extra or {}), "cmd.route": 1})
    for _ in range(cfg.precise_corrections):
        s = ctx.scenario_state(d.state())
        err = goal_error(s, goal)
        along = pa.frame(s)[0]
        if err[0] <= cfg.precise_tol[0] or abs(along) < 0.05:
            break
        motion = 1 if along < 0 else -1
        t1 = d.clock()
        while d.clock() - t1 < 30.0:
            st = d.state()
            s = ctx.scenario_state(st)
            a = pa.frame(s)[0]
            v = abs(float(s[0, K.V]))
            if (a >= -(v * cfg.coast_tau + v * v / (2 * cfg.decel)) - 0.01) if motion > 0 else \
                    (a <= v * cfg.coast_tau + v * v / (2 * cfg.decel) + 0.01):
                break
            d.tick(0.0, motion, speed=cfg.precise_min, extra={**(extra or {}), "cmd.route": 1, "cmd.precise": 1})
        d.stop(park=False, extra={**(extra or {}), "cmd.route": 1})
    return goal_error(ctx.scenario_state(d.state()), goal)


def goal_error(state, goal):
    """(pos m, |yaw| rad, |hitch| rad) of the tractor pose state (1, 6) from goal (4,)."""
    g = torch.as_tensor(goal, dtype=torch.float32)
    s = state[0]
    return (float(torch.hypot(s[0] - g[0], s[1] - g[1])), abs(float(K.wrap(s[2:3] - g[2])[0])),
            abs(float(K.wrap(s[3:4] - g[3])[0])))


def within(err, tol):
    return all(e <= t for e, t in zip(err, tol))


def summary_of(path):
    """Compact description of a path: legs as (direction, metres)."""
    if path is None:
        return None
    out = []
    for s, e, d in _legs(path):
        out.append([int(d), round(float(path[e, PS] - path[s, PS]), 1)])
    return out


def publish(route_file, spec, path, goal, active=True, phase="route"):
    """Best effort: write the route (scenario frame) for ats_bridge.livemap. Never raises."""
    if route_file is None:
        return
    try:
        o = spec.get("world_origin") or {}
        msg = {"scenario": spec.get("name"), "world_origin": [o.get("x"), o.get("z"), o.get("yaw")],
               "time": time.time(), "active": bool(active), "phase": phase,
               "handoff": [round(float(v), 4) for v in torch.as_tensor(goal).tolist()],
               "path": [] if path is None else [[round(float(r[0]), 3), round(float(r[1]), 3), int(r[PDIR])]
                                                for r in path[::2]] + [[round(float(path[-1, 0]), 3),
                                                                        round(float(path[-1, 1]), 3),
                                                                        int(path[-1, PDIR])]]}
        p = Path(route_file)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(msg))
        os.replace(tmp, p)
    except Exception:  # noqa: BLE001, S110 - display only
        pass


def drive_route(driver, ctx, goal=None, cfg=RouteDriveConfig(), show=print, extra=None, route_file=None,
                name="set-up"):
    """Autopilot: drive the truck to `goal` (scenario frame tractor x, z, yaw, hitch; default the spec's start =
    the expert's handoff pose). ctx: deploy.dock.DockObs. Returns a status dict ("ok", "no_route", "gave_up",
    "timeout"); raises only Abort (from the driver)."""
    d, env = driver, ctx.env
    goal = handoff_pose(ctx.spec) if goal is None else torch.as_tensor(goal, dtype=torch.float32)
    every = max(1, round(cfg.control_dt * d.cfg.rate))
    extra = dict(extra or {})
    t0 = d.clock()
    out = {"target": name, "status": None, "plans": [], "replans": [], "legs": 0}
    s = ctx.scenario_state(d.state())
    if within(goal_error(s, goal), cfg.handoff_tol) and abs(float(s[0, K.V])) < 0.05:
        out.update(status="ok", time_s=0.0, plan_s=0.0, drive_s=0.0, error=_err(goal_error(s, goal)))
        return out
    plan_s, retries, fol, pa, precise_used = 0.0, 0, None, None, False
    steer, motion, speed, k = 0.0, 0, cfg.slow, 0
    while True:
        if fol is None:
            if len(out["plans"]) >= cfg.max_plans:
                out["status"] = "gave_up"
                break
            d.stop(park=False, extra={**extra, "cmd.route": 1})
            s = ctx.scenario_state(d.state())
            tp = d.clock()
            path, info = plan_alive(d, env.sc, env.params, s[0, :4], goal, float(s[0, K.STEER]), cfg,
                                    extra={**extra, "cmd.route": 1})
            plan_s += d.clock() - tp
            info["from"] = [round(float(v), 3) for v in s[0, :4].tolist()]
            info["legs_m"] = summary_of(path)
            out["plans"].append(info)
            if path is None:
                show(f"  route to {name}: no route found ({info['tries']})")
                out["status"] = "no_route"
                break
            show(f"  route to {name}: {len(info['legs_m'])} legs {info['legs_m']} "
                 f"(planned in {info['plan_s']:.1f} s, margin {info['margin']})")
            publish(route_file, ctx.spec, path, goal, True, "driveback")
            fol, k = RouteFollower(path, env.params, cfg), 0
            pa = PrecisionApproach(goal, env.params, cfg) if cfg.precise else None
        st = d.state()
        if k % every == 0:
            s = ctx.scenario_state(st)
            r = fol.update(s)
            if pa is not None and not precise_used and not r["done"] and r["leg"] == r["legs"] - 1 and r["dir"] > 0 and \
                    pa.capturable(s) and pa.frame(s)[0] >= -(cfg.final_run + 1.0):
                r["done"] = True  # on the straight finish: the precision approach takes over without stopping
            steer, motion, speed = r["steer"], r["dir"], r["speed"]
            out["legs"] = max(out["legs"], r["leg"] + 1)
            if r["replan"]:
                show(f"  route to {name}: replan ({r['replan']})")
                out["replans"].append(r["replan"])
                fol = None
                continue
            if r["done"]:
                if pa is not None and not precise_used and pa.capturable(ctx.scenario_state(d.state())):
                    precise_handoff(d, ctx, goal, cfg, extra, show)
                    precise_used = True  # once per drive_route (retries hand off from wherever they arrive)
                d.stop(park=False, extra={**extra, "cmd.route": 1})
                s = ctx.scenario_state(d.state())
                err = goal_error(s, goal)
                if within(err, cfg.handoff_tol) or retries >= cfg.handoff_retries:
                    out["status"] = "ok" if within(err, cfg.handoff_tol) else "gave_up"
                    break
                retries += 1
                out["replans"].append(f"arrived off the goal {_err(err)}")
                fol = None
                continue
        d.tick(steer, motion, speed=speed, extra={**extra, "cmd.route": 1, "cmd.leg": out["legs"]})
        k += 1
        if fol is not None and fol.t > fol.limit:  # scales with the planned length (time_limit)
            out["status"] = "timeout"
            break
    d.stop(park=False)
    publish(route_file, ctx.spec, None, goal, False, "driveback")
    s = ctx.scenario_state(d.state())
    err = goal_error(s, goal)
    if out["status"] in ("timeout", "gave_up") and within(err, cfg.handoff_tol):
        out["status"] = "ok"
    out.update(time_s=d.clock() - t0, plan_s=plan_s, error=_err(err))
    out["drive_s"] = out["time_s"] - plan_s
    show(f"  route to {name} {out['status']}: {len(out['plans'])} plan(s), {out['drive_s']:.0f} s driving "
         f"(+{plan_s:.1f} s planning), error {out['error']}")
    return out


def pull_forward_path(sc, params, state, max_m=25.0, min_m=5.0, margin=0.3, step=0.25):
    """Straight forward path (route rows) from the tractor's pose along its heading (in the box: along the box
    centre line), cut where the rig's footprint (straight trailer behind it) would touch the yard edge or an
    obstacle (lofisim.route.blocked, `margin` m). None if less than min_m is free."""
    from lofisim.route import PHITCH, PSTEER, PX, PYAW, PZ, blocked
    x, z, yaw = (float(v) for v in state[0, :3])
    f = (-math.sin(yaw), -math.cos(yaw))
    n = int(max_m / step) + 1
    s = torch.arange(n, dtype=torch.float32) * step
    rows = torch.zeros(n, 7)
    rows[:, PX], rows[:, PZ], rows[:, PYAW] = x + s * f[0], z + s * f[1], yaw
    rows[:, PHITCH], rows[:, PSTEER], rows[:, PDIR], rows[:, PS] = float(state[0, K.HITCH]), 0.0, 1.0, s
    bad = blocked(sc, rows[:, :4], params, margin)
    free = torch.nonzero(~bad)  # contacts at the start (e.g. the trailer on the box's back line) are escaped
    if free.numel() == 0:
        return None
    k0 = max(int(free[0]), int(1.0 / step))
    hit = torch.nonzero(bad[k0:])
    end = n - 1 if hit.numel() == 0 else k0 + int(hit[0]) - int(2.0 / step)
    if end * step < min_m:
        return None
    return rows[:end + 1]


def pull_forward(driver, ctx, cfg=RouteDriveConfig(), show=print, extra=None, max_m=25.0):
    """Recover-first fallback when no route back to the set-up exists (tight yard): pull forward in a straight line
    (out along the box centre line when the rig is in the box) as far as the yard and obstacles allow (<= max_m),
    stop, and leave the rest to the expert (it was trained to pull up and re-back). Status dict like drive_route()."""
    d, env = driver, ctx.env
    t0 = d.clock()
    s = ctx.scenario_state(d.state())
    path = pull_forward_path(env.sc, env.params, s, max_m)
    out = {"target": "pull forward", "status": "no_room", "plans": [], "replans": [], "legs": 1}
    if path is None:
        show("  pull forward: no room ahead")
        return {**out, "time_s": 0.0, "plan_s": 0.0, "drive_s": 0.0, "moved_m": 0.0}
    fol = RouteFollower(path, env.params, cfg)
    every = max(1, round(cfg.control_dt * d.cfg.rate))
    extra = dict(extra or {})
    steer, motion, speed, k = 0.0, 0, cfg.slow, 0
    while True:
        st = d.state()
        if k % every == 0:
            r = fol.update(ctx.scenario_state(st))
            steer, motion, speed = r["steer"], r["dir"], r["speed"]
            if r["done"] or r["replan"] or fol.t > fol.limit:
                break
        d.tick(steer, motion, speed=speed, extra={**extra, "cmd.route": 1})
        k += 1
    d.stop(park=False)
    s1 = ctx.scenario_state(d.state())
    moved = float(torch.hypot(s1[0, 0] - s[0, 0], s1[0, 1] - s[0, 1]))
    out.update(status="ok" if moved >= 3.0 else "stuck", moved_m=round(moved, 2), time_s=d.clock() - t0, plan_s=0.0)
    out["drive_s"] = out["time_s"]
    show(f"  pull forward {out['status']}: {moved:.1f} m of {float(path[-1, PS]):.1f} m free ahead")
    return out


def _err(e):
    return {"pos_m": round(e[0], 3), "yaw_deg": round(math.degrees(e[1]), 2), "hitch_deg": round(math.degrees(e[2]), 2)}


def require(result):
    if result["status"] != "ok":
        raise_abort(f"route to {result['target']} failed ({result['status']}, error {result.get('error')}); "
                    "drive the rig nearer the set-up pose by hand or use --reset quickload")
    return result


def raise_abort(msg):
    from .ats_driver import Abort
    raise Abort(msg)
