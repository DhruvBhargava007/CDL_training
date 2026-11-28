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

Resets:
  reset="drive" (default)  no quickload. Every attempt starts with a drive-back to C0 (deploy.reposition), and
                      a rescue (or, with terminate, a failure) drives back to the pose recorded when the last
                      checkpoint was crossed (straightened), then the attempt continues (scorer.resume(), new
                      `segment`). The drive-back rows are logged with the old segment number and phase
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
        e.time = torch.tensor([float(scorer.t)])
        e.next_cp = torch.tensor([min(max(scorer.passed + 1, 1), 3)])

    def want(self):
        w = self.env.human()
        self.env.want = w
        return int(w[0])

    def obs(self):
        v = self.env._obs()[0].tolist()
        return {**dict(zip(self.keys, v)), **self.rig_obs}


# ---- steering policies -------------------------------------------------------
class ExpertSteer:
    """Expert only. expert: callable(obs dict) -> steering in [-1, 1]."""

    def __init__(self, expert):
        self.expert, self.e = expert, 0.0

    def reset(self, attempt=1, total=1):
        self.e = 0.0

    def control(self, obs, st, motion, ctx):
        self.e = float(self.expert(obs))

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
    if str(spec).endswith(".ts"):
        return ex.Expert(spec)
    f = ex.load_expert_batched(spec)
    keys = list(ex.EXPERT_KEYS)
    return lambda obs: float(f(torch.tensor([[float(obs[k]) for k in keys]]))[0])


# ---- runner --------------------------------------------------------------------
class DockRunner:
    def __init__(self, driver: Driver, spec, policy, out: Path, reset="drive", attempts=1, max_steer=None,
                 show=print, ask=input, slot_file=None, rules="recover", reposition_cfg=None, direction=None):
        """direction: None (the scripted HumanSpeed rule) or an object with reset() and want(st, auto) -> -1/0/+1,
        polled every tick during the attempt (rescue and start drive-backs stay autopilot)."""
        reset = {"start": "quickload"}.get(reset, reset)
        if reset not in ("drive", "quickload", "checkpoint"):
            raise ValueError("reset must be drive, quickload or checkpoint")
        if rules not in ("recover", "terminate"):
            raise ValueError("rules must be recover or terminate")
        from .reposition import RepositionConfig
        self.rules, self.rcfg = rules, reposition_cfg or RepositionConfig()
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
        """Drive-back to checkpoint `name` (C0: the spec start; else the tractor pose recorded at the crossing).
        Raises Abort if it does not get there."""
        from .reposition import Target, reposition, require
        p = self.ctx.env.params
        tgt = Target.start(self.ctx.spec, p) if name == "C0" or tractor is None else \
            Target.from_tractor(*tractor, p, name)
        r = reposition(self.d, self.ctx, tgt, self.rcfg, self.show)
        self.repositions.append(r)
        self.d.stop(park=False)
        return require(r)

    def go_to_start(self):
        """Truck at C0, stopped; with reset quickload / checkpoint, the slot holds C0."""
        d = self.d
        if self.reset == "drive":
            self.drive_to("C0")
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
            n0 = len(self.repositions)
            self._recorded_start(n)
            self._start_reset = self.repositions[n0] if len(self.repositions) > n0 else None
            r = self.run_attempt(n)
            self.results.append(r)
            extra = (f"score {r['score']['total']:.2f}, {r['encroachments']} encroachments, {r['rescues']} rescues"
                     if "score" in r else f"{len(r['failures'])} failures")
            self.show(f"attempt {n}: {r['outcome']} {r['time_s']:.1f} s, {r['pull_ups']} pull-ups, {extra}, "
                      f"resets {[round(x, 1) for x in r.get('reset_s', [])]}")
            if r.get("abort"):
                break
        return self.results

    def _recorded_start(self, n):
        """go_to_start with the drive-back recorded to attempt_NNN_start.parquet (kept on an abort too: a drive-back
        that jackknifed in ATS on 2026-11-26 left no log)."""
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
                    d.save_recording(self.out / f"attempt_{n:03d}_start.parquet", notes="drive-back to C0",
                                     attempt=n, scenario=self.spec["name"], phase="start_reset")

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

        def on_row(r):
            r["segment"] = seg[0]
            r["phase"] = {"running": "attempt", "failed": "reposition"}.get(scorer.status, "end")
            evs = scorer.feed(r) if scorer.status == "running" else []
            r["event"] = ";".join(e.get("id") or e.get("reason") or e["kind"] for e in evs) or None
            events.extend(evs)

        d.hooks = [on_row]
        d.tel.logging = True
        d.start_recording()
        every = max(1, round(CONTROL_DT * d.cfg.rate))
        k, motion = 0, 0
        try:
            while scorer.status == "running":
                st = d.state()
                if src is not None:  # the learner's lever; the driver stops before any gear change
                    motion = int(src.want(st, motion))
                if k % every == 0:
                    ctx.update(st, scorer)
                    if src is None:
                        motion = ctx.want()
                    else:
                        ctx.env.want = torch.tensor([motion])  # obs "wanted_gear" follows the learner
                    pol.control(ctx.obs(), st, motion, ctx)
                steer, extra = pol.tick(st, 1 / d.cfg.rate)
                d.tick(steer, motion, extra={**extra, "cmd.want": motion})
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
                    if self.reset == "checkpoint":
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
        result["start_reset"] = getattr(self, "_start_reset", None)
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
