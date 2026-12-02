"""Shared runner for the virtual alley dock in ATS: observation, speed model, scoring, resets, logging.

Each control step (10 Hz, the lofisim dt) the truck state is mapped into the scenario frame and loaded into a
one-env lofisim DockEnv. Its HumanSpeed rule picks R / F / stop (the stand-in for the human's lever), unless a
`direction` source is given (deploy.coach --direction keys: the learner's arrow keys, read every 60 Hz tick), its
_obs() builds the observation, and a SteerPolicy turns it into steering. The Driver holds the creep speed, shifts only
at a standstill and runs every safety check at 60 Hz. ats_bridge.scorer scores every telemetry row in the world
frame.

Rules (CLAUDE.md "The scenario"): rules="recover" (default) scores penalties and rescues; rules="terminate" is the
pre-2026-11-25 behaviour (a failure ends the segment). The scorer's status "failed" means: bring the rig back to
scorer.reset_checkpoint, then resume() (a rescue with recover, a failure with terminate).

Dock from anywhere (2026-11-30): every attempt starts wherever the truck stands. The route phase plans a route
(lofisim.route via deploy.route_drive) to the set-up pose (the spec's start, where the expert was trained) and
drives it with the route tracker: deploy.expert steers with the tracker only; deploy.coach blends the learner with
the tracker's steering (the tracker is the "expert" until the handoff). Direction: the tracker's legs, or with
--direction keys the learner's keys (driving against the route direction -> replan from where they stop). Replans:
more than max_dev (1.5 m) off the path, a stalled or folding leg, or (autopilot) arriving outside the handoff
tolerance. At the handoff the expert policy takes over (phase "attempt"). Rows carry cmd.route (1 / 0), which puts
ats_bridge.scorer in route mode: C0 = where the attempt began, C1 = set-up done, C2 / C3 unchanged; route-phase
direction changes are not pull-ups and the time limit counts from the set-up. The expert's own observation keeps
its training checkpoints (trailer swing, rear in the box), counted from the handoff (DockObs.handoff).

Resets:
  reset="drive" (default)  no quickload and no drive-back between attempts: the next attempt routes from where
                      the last one ended. A rescue (or, with terminate, a failure) drives the route back to the
                      set-up pose (--driveback route, default; --driveback legacy = deploy.reposition to the pose
                      recorded at the last checkpoint, straightened), then the attempt continues (scorer.resume(),
                      new `segment`). The drive-back rows are logged with the old segment number and phase
                      "reposition"; the scorer ignores them, so offline rescoring agrees.
  reset="quickload"   (alias "start", the old default) quicksave at C0 once; every attempt starts by quickloading C0.
                      terminate: a failure ends the attempt. recover: rescues still drive back.
  reset="checkpoint"  at each crossed checkpoint the truck stops, parks and quicksaves; a failure / rescue
                      quickloads it. ATS has one quicksave slot, so the next attempt needs a manual load of a named C0
                      save (prompted) unless only one attempt is run.
ATS quickload stops at a menu the plugin cannot pass (32 s measured), so quickload is opt-in.
"""
import contextlib
import json
import math
import os
import time
from pathlib import Path

import torch

from ats_bridge.geometry import rig_params, wrap
from ats_bridge.scorer import Rig, Scorer, to_local

from . import route_drive as RD
from .ats_driver import Abort, Driver, DriverConfig, QuickSlot
from .virtual import geofence, load_slot, start_pose_world, store_slot

CONTROL_DT = 0.1


class DockObs:
    """ATS state -> lofisim observation dict (rl.export key order) and the HumanSpeed gear choice."""

    def __init__(self, spec, configs, max_steer=None):
        from lofisim.env import OBS, DockEnv
        from lofisim.kinematics import ParamRanges
        rig = {**spec["rig"], "tractor": dict(spec["rig"]["tractor"]), "trailer": dict(spec["rig"]["trailer"])}
        # rig.calibrated: true -> the spec holds fitted (sysID) values; keep them over the raw config geometry
        if not spec["rig"].get("calibrated"):
            try:
                rp = rig_params(configs)
                rig["tractor"]["L1"], rig["tractor"]["hitch_offset"], rig["trailer"]["L2"] = \
                    rp["L1"], rp["hitch_offset"], rp["L2"]
            except (KeyError, ValueError):
                pass  # keep the spec's
        if max_steer is not None:
            rig["max_steer"] = max_steer
        self.spec = {**spec, "rig": rig}
        self.env = DockEnv(1, scenario=self.spec, ranges=ParamRanges.nominal(rig), auto_reset=False)
        self.keys = OBS
        o = spec["world_origin"]
        self.origin = (o["x"], o["z"], o["yaw"])
        p = self.env.params
        self.rig_obs = {"L1": float(p.L1[0]), "hitch_offset": float(p.hitch_offset[0]), "L2": float(p.L2[0]),
                        "max_steer": float(p.max_steer[0])}
        # "legacy": the scorer's checkpoints are the expert's (no route phase); "route": routing to the set-up;
        # "dock": after the handoff, the expert's training checkpoints counted from there (self.cp, self.t0)
        self.mode, self.cp, self.t0 = "legacy", 1, 0.0
        # slot-shape experts (contract expert_v3: rl.export keys + lofisim.multi.LAYOUT_OBS) also need the layout
        # features; load_expert() turns this on when the expert declares them
        self.need_layout, self._layout = False, None
        self.need_rays = False  # contract expert_v4: + lofisim.rays.RAY_KEYS (obstacle clearance rays)
        self.dir_fn = None  # contract expert_v4b: the expert's own direction (obs dict -> -1 / 0 / +1)

    def layout_obs(self):
        """dict of the 7 lofisim.multi.LAYOUT_OBS values for the current state (static slot/yard features from the
        spec, incl. obstacles_world via lofisim.scenario.obstacles_of, plus obstacle and yard clearance)."""
        if self._layout is None:
            from lofisim.multi import LayoutObs
            self._layout = LayoutObs(self.spec)
        return self._layout.as_dict(self.env.state, self.env.params)

    def ray_obs(self):
        """dict of the lofisim.rays.RAY_KEYS values (spec obstacles incl. obstacles_world, the yard line)."""
        from lofisim.rays import RAY_KEYS, scenario_ray_features
        v = scenario_ray_features(self.env.sc, self.env.state, self.env.params)[0].tolist()
        return dict(zip(RAY_KEYS, v))

    def route(self):
        self.mode, self.cp = "route", 1

    def handoff(self, t, keep_time=False):
        """The expert takes over at scorer time t: its C1 (trailer swing) / C2 (rear in the box) count from here."""
        if not (keep_time and self.mode == "dock"):
            self.t0 = t
        self.mode, self.cp = "dock", 1

    def _advance(self):
        """Expert-side checkpoints, as lofisim.DockEnv.step (monotonic; a rescue pose may satisfy several)."""
        e, sc = self.env, self.env.sc
        cps, st = sc.spec["checkpoints"], sc.spec["start"]
        yaw0 = st["tractor_yaw"] + st["hitch"]
        toward = 1 if math.remainder(sc.into_yaw + math.pi - yaw0, 2 * math.pi) >= 0 else -1
        if self.cp == 1:
            from lofisim.kinematics import trailer_yaw
            from lofisim.kinematics import wrap as kwrap
            if float(kwrap(trailer_yaw(e.state) - yaw0)[0]) * toward >= cps["C1"]["min_yaw_change"]:
                self.cp = 2
        if self.cp == 2:
            err = sc.trailer_errors(e.state, e.params)
            if float(err["depth"][0]) >= cps["C2"]["min_depth"] and abs(float(err["rear_u"][0])) < sc.box_width / 2:
                self.cp = 3

    def reset(self, fresh=True):
        self.env.human.reset(torch.ones(1, dtype=torch.bool), fresh)

    def scenario_state(self, st):
        """TruckState (world) -> (1, 6) lofisim state in the scenario frame."""
        x, z = to_local(*self.origin, st.x, st.z)
        steer = (st.steer_eff or 0.0) * self.rig_obs["max_steer"]  # ASSUMPTION: effective steering is linear
        return torch.tensor([[x, z, wrap(st.yaw - self.origin[2]), st.hitch or 0.0, st.v, steer]])

    def update(self, st, scorer):
        e = self.env
        e.state = self.scenario_state(st)
        e.gear = torch.tensor([st.gear])
        if self.mode == "legacy":
            e.time = torch.tensor([float(scorer.t)])
            e.next_cp = torch.tensor([min(max(scorer.passed + 1, 1), 3)])
        elif self.mode == "route":
            e.time = torch.tensor([0.0])
            e.next_cp = torch.tensor([1])
        else:
            e.time = torch.tensor([max(float(scorer.t) - self.t0, 0.0)])
            self._advance()
            e.next_cp = torch.tensor([self.cp])

    def want(self):
        w = self.env.human()  # also keeps the scripted rule's state current
        if self.dir_fn is not None:  # expert_v4b decides forward / stop / reverse itself
            w = torch.tensor([int(self.dir_fn(self.obs()))])
        self.env.want = w
        return int(w[0])

    def obs(self):
        v = self.env._obs()[0].tolist()
        out = {**dict(zip(self.keys, v)), **self.rig_obs}
        if self.need_layout:
            out.update(self.layout_obs())
        if self.need_rays:
            out.update(self.ray_obs())
        return out


# ---- steering policies -------------------------------------------------------
class ExpertSteer:
    """Expert only. expert: callable(obs dict) -> steering in [-1, 1]."""

    def __init__(self, expert):
        self.expert, self.e = expert, 0.0

    def reset(self, attempt=1, total=1):
        self.e = 0.0

    def control(self, obs, st, motion, ctx, expert=None):
        """expert: the route tracker's steering during the route phase (used instead of the policy)."""
        self.e = float(self.expert(obs)) if expert is None else float(expert)

    def tick(self, st, dt):
        return self.e, {"cmd.expert": self.e}


def load_expert(spec, dock_obs=None):
    """'planner' (lofisim geometric controller), a .ts file from rl.export, or a training .pt checkpoint."""
    if spec == "planner":
        from lofisim.planner import steer
        return lambda obs: float(steer(dock_obs.env)[0])
    import rl.export as ex
    loader = getattr(ex, "load_expert", None)
    if loader is not None:
        return loader(spec)
    from lofisim.multi import LAYOUT_OBS
    from lofisim.rays import RAY_KEYS
    if str(spec).endswith(".ts"):
        e = ex.Expert(spec)  # keys from the file's spec.json
        if dock_obs is not None and any(k in LAYOUT_OBS for k in e.keys):
            dock_obs.need_layout = True
        if dock_obs is not None and any(k in RAY_KEYS for k in e.keys):
            dock_obs.need_rays = True
        if dock_obs is not None and (getattr(e, "spec", None) or {}).get("direction"):
            dock_obs.dir_fn = lambda obs: int(e.module.direction(e.vector(obs))[0])
        return e
    k = torch.load(spec, map_location="cpu", weights_only=True)
    n_e, n_l = len(ex.EXPERT_KEYS), len(LAYOUT_OBS)
    keys = list(ex.EXPERT_KEYS) + (list(LAYOUT_OBS) if k["obs_dim"] >= n_e + n_l else []) + \
        (list(RAY_KEYS) if k["obs_dim"] == n_e + n_l + len(RAY_KEYS) else [])
    if dock_obs is not None and len(keys) > n_e:
        dock_obs.need_layout = True
    if dock_obs is not None and len(keys) > n_e + n_l:
        dock_obs.need_rays = True
    f = ex.load_expert_batched(spec)
    return lambda obs: float(f(torch.tensor([[float(obs[k]) for k in keys]]))[0])


# ---- runner --------------------------------------------------------------------
class DockRunner:
    def __init__(self, driver: Driver, spec, policy, out: Path, reset="drive", attempts=1, max_steer=None,
                 show=print, ask=input, slot_file=None, rules="recover", reposition_cfg=None, direction=None,
                 driveback="route", route_cfg=None, route_file=None):
        """direction: None (the scripted HumanSpeed rule and the route's legs) or an object with reset() and
        want(st, auto) -> -1/0/+1, polled every tick during the attempt (rescue drive-backs stay autopilot).
        driveback: "route" (lofisim.route to the set-up pose, works from any pose) or "legacy" (deploy.reposition).
        route_file: where to publish the planned route for ats_bridge.livemap (None: not published)."""
        reset = {"start": "quickload"}.get(reset, reset)
        if reset not in ("drive", "quickload", "checkpoint"):
            raise ValueError("reset must be drive, quickload or checkpoint")
        if rules not in ("recover", "terminate"):
            raise ValueError("rules must be recover or terminate")
        if driveback not in ("route", "legacy"):
            raise ValueError("driveback must be route or legacy")
        from .reposition import RepositionConfig
        self.rules, self.rcfg = rules, reposition_cfg or RepositionConfig()
        self.driveback, self.route_cfg, self.route_file = driveback, route_cfg or RD.RouteDriveConfig(), route_file
        if None in (spec.get("world_origin") or {}).values() or not spec.get("world_origin"):
            raise Abort("scenario has no world_origin: anchor it with python -m deploy.virtual anchor")
        self.d, self.spec, self.policy, self.out = driver, spec, policy, Path(out)
        self.direction = direction
        self.reset, self.attempts, self.show, self.ask = reset, attempts, show, ask
        self.slot = QuickSlot(driver)
        self.slot_file = slot_file
        self.ctx = DockObs(spec, driver.tel.configs, max_steer)
        self.results = []
        self.reset_times = []
        self.repositions = []  # status dict of every drive-back

    def _store(self):
        kw = {} if self.slot_file is None else {"path": self.slot_file}
        store_slot(self.spec["name"], self.slot.holds, self.slot.pose, **kw)

    def at_start(self, st, tol=0.5, yaw_tol=0.0524):  # 3 deg
        x, z, yaw = start_pose_world(self.spec)
        return math.dist((st.x, st.z), (x, z)) < tol and abs(wrap(st.yaw - yaw)) < yaw_tol

    def drive_to(self, name, tractor=None):
        """Rescue drive-back for checkpoint `name`. route: to the set-up pose (the expert's handoff pose, = the
        spec start) from any pose; legacy: deploy.reposition to C0 (the spec start) or to the tractor pose recorded
        at the crossing, straightened. Raises Abort if it does not get there."""
        if self.driveback == "route":
            r = RD.drive_route(self.d, self.ctx, None, self.route_cfg, self.show, extra={"cmd.reposition": 1},
                               route_file=self.route_file, name=f"set-up (rescue to {name})")
            self.repositions.append(r)
            self.d.stop(park=False)
            if r["status"] != "ok":  # recover first: no route back (tight yard) -> pull forward, expert re-backs
                pf = RD.pull_forward(self.d, self.ctx, self.route_cfg, self.show, extra={"cmd.reposition": 1})
                self.repositions.append(pf)
                if pf["status"] in ("ok", "no_room", "stuck"):  # no room either: the expert resumes in place
                    if pf["status"] != "ok":
                        self.show("  rescue: no route back and no room ahead; the expert resumes from here")
                        pf = {**pf, "status": "resume_in_place"}
                    return pf
            return RD.require(r)
        from .reposition import Target, reposition, require
        p = self.ctx.env.params
        tgt = Target.start(self.ctx.spec, p) if name == "C0" or tractor is None else \
            Target.from_tractor(*tractor, p, name)
        r = reposition(self.d, self.ctx, tgt, self.rcfg, self.show)
        self.repositions.append(r)
        self.d.stop(park=False)
        return require(r)

    def go_to_start(self):
        """reset quickload / checkpoint: truck at the spec start, stopped, the slot holds C0. reset drive: nothing
        (the attempt routes from wherever the truck is)."""
        d = self.d
        if self.reset == "drive":
            return
        st = d.state()
        if self.at_start(st):
            if self.slot.holds != "C0":
                self.slot.save("C0")
                self._store()
            return
        kw = {} if self.slot_file is None else {"path": self.slot_file}
        saved = load_slot(self.spec["name"], **kw)
        if self.slot.holds is None and saved:
            self.slot.holds, self.slot.pose = saved["holds"], tuple(saved["pose"])
        if self.slot.holds == "C0":
            self.reset_times.append(self.slot.load("C0")[0])
            return
        d.stop(park=True)
        d.close()  # the user drives / loads; nothing of ours is held meanwhile
        self.ask(f'Load your named save of the anchored start ("{self.spec["name"]}_C0"), unpause, press Enter: ')
        d.arm()
        if not self.at_start(d.state()):
            raise Abort("truck is not at the scenario start pose")
        self.slot.save("C0")
        self._store()

    def run(self):
        self.out.mkdir(parents=True, exist_ok=True)
        for n in range(1, self.attempts + 1):
            if self.reset != "drive":
                self._recorded_start(n)
            r = self.run_attempt(n)
            self.results.append(r)
            extra = (f"score {r['score']['total']:.2f}, {r['encroachments']} encroachments, {r['rescues']} rescues"
                     if "score" in r else f"{len(r['failures'])} failures")
            ro = r.get("route") or {}
            self.show(f"attempt {n}: {r['outcome']} {r['time_s']:.1f} s (set-up {r.get('setup_s') or 0:.1f} s, "
                      f"{len(ro.get('plans', []))} route plan(s)), {r['pull_ups']} pull-ups, {extra}, "
                      f"resets {[round(x, 1) for x in r.get('reset_s', [])]}")
            if r.get("abort"):
                break
        return self.results

    def _recorded_start(self, n):
        """go_to_start (quickload modes) recorded to attempt_NNN_start.parquet (kept on an abort too)."""
        d = self.d
        rec = hasattr(d, "start_recording") and getattr(d, "tel", None) is not None
        if rec:
            d.tel.logging = True
            d.start_recording()
        try:
            self.go_to_start()
        finally:
            if rec:
                with contextlib.suppress(Exception):
                    d.save_recording(self.out / f"attempt_{n:03d}_start.parquet", notes="reset to C0",
                                     attempt=n, scenario=self.spec["name"], phase="start_reset")

    # ---- route phase ------------------------------------------------------------------------------------------
    def _plan(self, route, extra=None):
        """Plan from the current pose (truck stopped; the driver loop stays alive). Abort if no route."""
        d, ctx, cfg = self.d, self.ctx, self.route_cfg
        if len(route["plans"]) >= cfg.max_plans:
            raise Abort(f"route to the set-up: gave up after {len(route['plans'])} plans ({route['replans']})")
        s = ctx.scenario_state(d.state())
        tp = d.clock()
        path, info = RD.plan_alive(d, ctx.env.sc, ctx.env.params, s[0, :4], None, float(s[0, 5]), cfg,
                                   extra={"cmd.route": 1, **(extra or {})})
        info["clock_s"] = d.clock() - tp
        info["from"] = [round(float(v), 3) for v in s[0, :4].tolist()]
        info["legs_m"] = RD.summary_of(path)
        route["plans"].append(info)
        if path is None:
            raise Abort(f"no route to the set-up pose from {info['from']} ({info['tries']}); move the truck or "
                        "use --reset quickload")
        self.show(f"  route to set-up: {len(info['legs_m'])} legs {info['legs_m']} (planned in "
                  f"{info['plan_s']:.1f} s, margin {info['margin']})")
        RD.publish(self.route_file, ctx.spec, path, RD.handoff_pose(ctx.spec), True, "route")
        return RD.RouteFollower(path, ctx.env.params, cfg)

    def run_attempt(self, n):
        d, ctx, pol = self.d, self.ctx, self.policy
        scorer = Scorer(self.spec, Rig.build(self.spec, d.tel.configs), "world", self.rules)
        ctx.reset(True)
        pol.reset(attempt=n, total=self.attempts)
        src = self.direction
        if src is not None:
            src.reset()
        seg, events, resets, abort = [0], [], [], None
        poses = {}  # checkpoint id -> tractor pose (scenario frame) when it was crossed
        drives = []
        route = {"plans": [], "replans": [], "handoff_error": None, "handoff_t": None}
        phase = ["route"]
        rcfg = self.route_cfg

        def on_row(r):
            r["segment"] = seg[0]
            r["phase"] = {"running": "route" if phase[0] == "route" else "attempt",
                          "failed": "reposition"}.get(scorer.status, "end")
            evs = scorer.feed(r) if scorer.status == "running" else []
            r["event"] = ";".join(e.get("id") or e.get("reason") or e["kind"] for e in evs) or None
            events.extend(evs)

        every = max(1, round(CONTROL_DT * d.cfg.rate))
        k, motion = 0, 0
        try:
            d.stop(park=False)
            ctx.route()
            d.hooks = [on_row]
            d.tel.logging = True
            d.start_recording()
            fol = self._plan(route)
            pending, against, retries, precise_done = None, False, 0, False
            r_steer, speed, route_dir = 0.0, None, 0
            while scorer.status == "running":
                st = d.state()
                if src is not None:  # the learner's lever; the driver stops before any gear change
                    motion = int(src.want(st, motion))
                if k % every == 0:
                    ctx.update(st, scorer)
                    if phase[0] == "route":
                        if fol.t > fol.limit:  # per plan, scaled with its length (route_drive.time_limit)
                            raise Abort(f"route to the set-up took over {fol.limit:.0f} s")
                        r = fol.update(ctx.env.state)
                        still = abs(st.v) < 0.05
                        if src is None and rcfg.precise and not precise_done:  # precision final approach
                            goal = RD.handoff_pose(ctx.spec)
                            pa = RD.PrecisionApproach(goal, ctx.env.params, rcfg)
                            s_now = ctx.env.state
                            early = (not r["done"] and r["leg"] == r["legs"] - 1 and r["dir"] > 0 and
                                     pa.capturable(s_now) and pa.frame(s_now)[0] >= -(rcfg.final_run + 1.0))
                            if early or (r["done"] and still and pa.capturable(s_now)):
                                RD.precise_handoff(d, ctx, goal, rcfg, {"cmd.want": 0}, self.show)
                                precise_done = True
                                st = d.state()
                                ctx.update(st, scorer)
                                r = {**r, "done": True}
                                still = abs(st.v) < 0.05
                        if src is not None and not r["done"] and r["dir"] and motion == -r["dir"] and \
                                st.v * motion > 0.1:
                            against = True  # the learner drives against the route: replan once they stop
                        if pending is None and r["replan"]:
                            pending = r["replan"]
                        if pending is None and against and still and motion == 0:
                            pending = "learner drove against the route direction"
                        if pending is not None and (src is None or (still and motion == 0)):
                            if against:
                                pending = "learner drove against the route direction"
                            self.show(f"  route to set-up: replan ({pending})")
                            route["replans"].append(pending)
                            d.stop(park=False, extra={"cmd.route": 1, "cmd.want": 0})
                            fol = self._plan(route)
                            pending, against = None, False
                            continue
                        if r["done"]:
                            hand = src is not None
                            if src is None:
                                if not still:
                                    motion, speed = 0, None
                                else:
                                    err = RD.goal_error(ctx.env.state, RD.handoff_pose(ctx.spec))
                                    hand = RD.within(err, rcfg.handoff_tol) or retries >= rcfg.handoff_retries
                                    if not hand:
                                        retries += 1
                                        pending = f"arrived off the set-up pose {RD._err(err)}"
                                        continue
                            if hand:
                                err = RD.goal_error(ctx.env.state, RD.handoff_pose(ctx.spec))
                                route["handoff_error"], route["handoff_t"] = RD._err(err), scorer.t
                                self.show(f"  handoff to the expert at {scorer.t:.1f} s, error {route['handoff_error']}")
                                phase[0] = "dock"
                                RD.publish(self.route_file, ctx.spec, None, RD.handoff_pose(ctx.spec), False, "dock")
                                ctx.handoff(scorer.t)
                                ctx.reset(True)
                                ctx.update(st, scorer)
                        else:
                            r_steer, speed = r["steer"], min(r["speed"], d.cfg.creep)
                            route_dir = r["dir"]
                            if src is None:
                                motion = r["dir"]
                    if phase[0] == "dock":
                        speed = None
                        if src is None:
                            motion = ctx.want()
                        else:
                            ctx.env.want = torch.tensor([motion])  # obs "wanted_gear" follows the learner
                        pol.control(ctx.obs(), st, motion, ctx)
                    else:
                        ctx.env.want = torch.tensor([motion])
                        pol.control(ctx.obs(), st, motion, ctx, expert=r_steer)
                steer, extra = pol.tick(st, 1 / d.cfg.rate)
                routing = phase[0] == "route"
                d.tick(steer, motion, speed=speed,
                       extra={**extra, "cmd.want": motion, "cmd.route": int(routing),
                              **({"cmd.route_dir": route_dir} if routing else {})})
                k += 1
                for e in events:
                    self.show(f"  {e['t']:6.1f}s {e['kind']} {e.get('id') or e.get('reason')}")
                    if e["kind"] == "checkpoint":
                        poses[e["id"]] = ctx.scenario_state(d.state())[0, :4].tolist()
                    if e["kind"] == "checkpoint" and self.reset == "checkpoint" and e["id"] in ("C1", "C2") \
                            and scorer.status == "running":
                        self.slot.save(e["id"])
                        self._store()
                        d.set_parking(False)
                events.clear()
                if scorer.status == "failed":
                    to = scorer.reset_checkpoint
                    if self.reset == "checkpoint" and self.slot.holds is not None:
                        d.stop(park=True)
                        sec, _ = self.slot.load(self.slot.holds)
                    elif self.reset == "quickload" and self.rules == "terminate":
                        d.stop(park=True)
                        break
                    else:
                        d.stop(park=False)
                        t0 = d.clock()
                        drives.append(self.drive_to(to, poses.get(to)))
                        sec = d.clock() - t0
                    resets.append(sec)
                    scorer.resume()
                    seg[0] += 1
                    ctx.reset(False)
                    # the rig is back at the set-up pose (or a checkpoint pose): the expert drives from here
                    ctx.handoff(scorer.t, keep_time=True)
                    if phase[0] == "route":
                        route["handoff_t"] = scorer.t
                    phase[0] = "dock"
                    pol.reset(attempt=n, total=self.attempts)
                    if src is not None:
                        src.reset()
                        motion = 0
            d.stop(park=True)
        except Abort as e:
            abort = e
        d.hooks = []
        result = scorer.result()
        if abort is not None:
            result["outcome"], result["abort"] = "aborted", abort.reason
        result["reset_s"] = resets
        result["repositions"] = drives
        result["route"] = route
        result["reset_policy"] = self.reset
        base = self.out / f"attempt_{n:03d}"
        path = d.save_recording(base.with_suffix(".parquet"), notes=f"deploy {type(pol).__name__}", attempt=n,
                                scenario=self.spec["name"], outcome=result["outcome"], reset_policy=self.reset,
                                rules=self.rules)
        result["parquet"] = str(path) if path else None
        tmp = base.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(result, indent=2, default=str) + "\n")
        os.replace(tmp, base.with_suffix(".json"))
        if abort is not None:
            raise abort
        return result


def driver_config(spec, creep=1.0, speed_cap=2.0, max_pedal=0.5, reverse_swap=False, rules="recover"):
    _, radius = geofence(spec)
    # the scorer acts first (terminate: the jackknife failure; recover: the hard-hitch rescue); the driver cap is
    # the hard stop above it
    lim = spec["failure"]["max_hitch"]
    if rules == "recover":
        lim = max(lim, (spec.get("rescue") or {}).get("hard_hitch", math.pi / 2))
    cap = lim + math.radians(5)
    return DriverConfig(creep=creep, speed_cap=speed_cap, max_pedal=max_pedal, geofence=radius, hitch_cap=cap,
                        reverse_swap=reverse_swap)


def add_args(ap):
    ap.add_argument("--scenario", type=Path, required=True, help="an anchored scenarios/*_virtual_*.yaml")
    ap.add_argument("--attempts", type=int, default=1)
    ap.add_argument("--reset", choices=("drive", "quickload", "start", "checkpoint"), default="drive",
                    help="drive: drive-back resets (default); quickload (= start): quickload C0 at each attempt; "
                         "checkpoint: quicksave/quickload at C1 and C2 too")
    ap.add_argument("--rules", choices=("recover", "terminate"), default="recover")
    ap.add_argument("--driveback", choices=("route", "legacy"), default="route",
                    help="rescue drive-back: route (lofisim.route to the set-up pose, from any pose; default) or "
                         "legacy (deploy.reposition to the last checkpoint pose)")
    ap.add_argument("--creep", type=float, default=1.0)
    ap.add_argument("--speed-cap", type=float, default=2.0)
    ap.add_argument("--max-pedal", type=float, default=0.5)
    ap.add_argument("--max-steer", type=float, help="rad; default from the scenario rig")
    ap.add_argument("--reverse-swap", action="store_true")
    ap.add_argument("--yard-confirmed", action="store_true")
    ap.add_argument("--delay", type=float, default=0.0)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "data/deploy")
    ap.add_argument("--sim", action="store_true", help="dry run in the in-process fake ATS")


def setup(a, show=print):
    """(driver, spec, world or None). Anchors a fresh virtual spec in the fake when --sim."""
    import sys

    from ats_bridge.scorer import load_scenario

    from .ats_driver import connect, truck_state
    if not a.yard_confirmed:
        sys.exit("refusing to move the truck: confirm the yard is clear with --yard-confirmed")
    spec = load_scenario(a.scenario)
    world = None
    if a.sim:
        from .fake_ats import FakeATS
        from .virtual import anchor
        r = spec["rig"]
        kw = {"L1": r["tractor"]["L1"], "hitch_offset": r["tractor"]["hitch_offset"], "L2": r["trailer"]["L2"],
              "max_steer": r["max_steer"]}
        anchored = spec.get("world_origin") and None not in spec["world_origin"].values()
        if anchored:
            x, z, yaw = start_pose_world(spec)
            world = FakeATS(x=x, z=z, yaw=yaw, hitch=spec["start"]["hitch"], **kw)
        else:
            world = FakeATS(**kw)
            spec = anchor(spec, truck_state(world.tel.row, world.tel.configs), world.tel.configs, "sim")
        inputs, tel = world.inputs, world.tel
    else:
        inputs, tel = connect()
        time.sleep(max(a.delay, 0.0))
    cfg = driver_config(spec, a.creep, a.speed_cap, a.max_pedal, a.reverse_swap, getattr(a, "rules", "recover"))
    d = world.driver(cfg, show) if world else Driver(inputs, tel, cfg, show=show)
    (cx, cz), _ = geofence(spec)
    d.anchor = (cx, cz)
    return d, spec, world
