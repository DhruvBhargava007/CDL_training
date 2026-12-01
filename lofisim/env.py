"""RL environment.

env = DockEnv(num_envs=4096, scenario=DEFAULT, device="cpu", ranges=None, dt=0.1, substeps=2,
              speed_mode="human", start_noise=(0., 0., 0.), auto_reset=True, reset_to="start", seed=0,
              weights=None, human=None, rules="recover")  # human: HumanSpeed kwargs
obs = env.reset(mask=None, checkpoint=None)            # obs (B, OBS_DIM); checkpoint: None or (B,) long
obs, reward, terminated, truncated, info = env.step(action)   # gymnasium-style, all (B,)

Action. action[:, 0] is normalized steering, left positive (the only thing expert/coach/learner control).
Speed and gear belong to the human, so speed_mode="human" (default, act_dim 1) lets the HumanSpeed rule choose
R / F / stop from the state. speed_mode="action" (act_dim 2) lets the caller play the human's pedals and lever:
action[:, 1] < -1/3 reverse, > 1/3 forward, otherwise stop. In both, speed follows a first-order, acceleration
limited creep profile, and a direction change needs a standstill plus `shift_delay`.

Rules (CLAUDE.md "The scenario", INTERFACES.md "Rules: recover first").
rules="recover" (default since 2026-11-25): mistakes are penalty events, not terminations. Per step (after the
substeps, i.e. at the 10 Hz rate the scorer sees): pull-up (forward after reverse, PULL_DIST), encroachment (rising
edge of: any footprint over the yard line or a box line, or touching a cone; one count per contact episode) and
jackknife warning (rising edge of |hitch| > failure.max_hitch). A rescue restores the snapshot of the last crossed
checkpoint (standing still, same params; attempt time, pull-ups and penalties keep accumulating; the segment's
pull-up count and timer restart) when the segment has rescue.max_pullups_per_segment pull-ups, lasts
rescue.max_segment_s, or |hitch| > rescue.hard_hitch. A rescue is NOT an episode end: the returned obs is the
restored one. terminated: success, or hard stop (a footprint corner more than hard_stop.yard_margin outside the yard,
failure code 5). truncated: time limit (code 4). Auto-reset always restarts finished envs at C0 (reset_to is
ignored). Reward adds weights encroach / jackknife (per event), contact (per second in contact) and rescue (per
rescue); hard stop uses "failure". info adds encroachments, jackknifes, rescues, rescued (this step),
rescue_reason (0 none, 1 hard hitch, 2 pull-ups, 3 segment time), seg_pullups, encroaching, penalty_points and
score (CDL-style: penalty points + final position points from `penalties`, meaningful at the episode end).
Static obstacles (spec `obstacles`, lofisim.scenario) count like cones: contact is an encroachment (recover) or a
"cone" failure (terminate), and info["clearance"] includes them; the observation's clearance column stays
cones-only (S.cone_clearance) because no policy was trained with obstacles.
rules="terminate" (the pre-2026-11-25 rules, kept so old results reproduce bit for bit):
terminated: success, yard, cone or hitch failure. truncated: time limit only (failure code 4; the spec counts it
as a failure, but for RL it is a truncation so values can be bootstrapped from info["final_obs"]).
With auto_reset, finished rows of the returned obs are the new episode's first obs; info holds the pre-reset
values (final_obs, success, failure, checkpoint, pullups, time, errors, reward_terms, clearance).
reset_to="checkpoint" restarts failed envs from the snapshot taken at the last crossed checkpoint (standing still;
params kept, attempt time and pull-ups keep accumulating as in the scorer); successes and timeouts restart at C0.
"""
import math

import torch

from . import kinematics as K
from . import scenario as S

PULL_DIST = 0.25  # m
FAIL = {"none": 0, "yard": 1, "cone": 2, "hitch": 3, "timeout": 4, "hard_stop": 5}
RESCUE = {"none": 0, "hard_hitch": 1, "pullups": 2, "segment_time": 3}
OBS = ("tractor_u", "tractor_depth", "tractor_sin", "tractor_cos", "axle_u", "axle_depth", "trailer_sin",
       "trailer_cos", "hitch_sin", "hitch_cos", "speed", "steer", "gear", "rear_u", "rear_depth", "clearance",
       "next_is_c1", "next_is_c2", "next_is_c3", "time_frac", "wanted_gear")
OBS_DIM = len(OBS)
DEFAULT_WEIGHTS = {"progress": 1.0, "checkpoint": 2.0, "success": 20.0, "failure": -20.0, "time": -0.01,
                   "pullup": -0.5, "smooth": -0.05,
                   # rules="recover" only: costly, not terminal
                   "encroach": -3.0, "contact": -1.0, "jackknife": -3.0, "rescue": -10.0}


class HumanSpeed:
    """Scripted stand-in for the human's gear choice. Optionally drive forward `position` metres first (per-env
    uniform range), then reverse; pull forward when nearly jackknifed, lined up badly at the opening, or about to
    touch a cone (also from inside the box, after C2); re-back; repeat as often as needed; stop at depth.
    Thresholds are guesses until pilot data exists."""

    def __init__(self, env, pull_hitch=0.90, pull_dist=14.0, entry_lateral=0.25, entry_theta=0.10,
                 min_clearance=0.06, position=(0., 0.)):
        self.env, self.ph, self.pd, self.el, self.et = env, pull_hitch, pull_dist, entry_lateral, entry_theta
        self.mc, self.position = min_clearance, position
        z = torch.zeros(env.B, device=env.device)
        self.pulling, self.by_hitch, self.start = z.bool(), z.bool(), torch.zeros(env.B, 2, device=env.device)
        self.positioning, self.pos_dist = z.bool(), z.clone()

    def reset(self, mask, fresh):
        self.pulling = self.pulling & ~mask
        self.positioning = self.positioning & ~mask
        if fresh and self.position[1] > 0:
            lo, hi = self.position
            d = lo + (hi - lo) * torch.rand(self.env.B, device=self.env.device, generator=self.env.gen)
            self.pos_dist = torch.where(mask, d, self.pos_dist)
            self.positioning = self.positioning | mask
            self.start = torch.where(mask[:, None], self.env.state[:, :2], self.start)

    def __call__(self):
        e = self.env
        st, err = e.state, e.sc.trailer_errors(e.state, e.params)
        hitch = st[:, K.HITCH].abs()
        ahead = st[:, :2] + (e.params.L1 + e.sc.spec["rig"]["tractor"]["front_overhang"] + 2.0)[:, None] * \
            K.fwd(st[:, K.YAW])
        edge = ~S.in_polygon(ahead, e.sc.polygon)
        entry = err["depth"] > -1.5
        bad = entry & (err["depth"] < 1.0) & ((err["rear_u"].abs() > self.el) | (err["theta"].abs() > self.et))
        close = entry & (S.clearance(e.sc, e.sc.rects(st, e.params)) < self.mc) & (st[:, K.V] < -0.05)
        jack = hitch > self.ph
        start = (bad | close | jack) & ~self.pulling & ~self.positioning & ~edge
        self.start = torch.where(start[:, None], st[:, :2], self.start)
        self.by_hitch = torch.where(start, jack & ~bad & ~close, self.by_hitch)
        self.pulling = self.pulling | start
        gone = (st[:, :2] - self.start).norm(dim=-1)
        self.positioning = self.positioning & (gone < self.pos_dist) & ~edge
        stop = ((gone > self.pd) & (err["depth"] < -4)) | (self.by_hitch & (hitch < 0.15) & (gone > 3)) | edge
        self.pulling = self.pulling & ~stop
        c3 = e.sc.spec["checkpoints"]["C3"]
        v = st[:, K.V].abs()
        coast = v * e.params.speed_tau + v * v / (2 * e.params.accel_max)  # generous stopping distance
        ok = err["lateral"].abs() < c3["max_lateral"]
        park = ok & ((err["depth"] + coast > c3["min_depth"] + 0.6) | (err["depth"] > c3["min_depth"] + 0.1))
        over = err["depth"] > e.sc.box_depth - 0.1  # backed too far: ease forward
        park, forward = park & ~over, self.pulling | self.positioning | over
        return torch.where(park, 0, torch.where(forward, 1, -1))


class DockEnv:
    obs_dim = OBS_DIM

    def __init__(self, num_envs=4096, scenario=S.DEFAULT, device="cpu", ranges=None, dt=0.1, substeps=2,
                 speed_mode="human", start_noise=(0., 0., 0.), auto_reset=True, reset_to="start", seed=0,
                 weights=None, human=None, rules="recover"):
        if speed_mode not in ("human", "action") or reset_to not in ("start", "checkpoint"):
            raise ValueError("bad speed_mode or reset_to")
        if rules not in ("recover", "terminate"):
            raise ValueError("rules must be recover or terminate")
        self.rules = rules
        self.B, self.device, self.dt, self.substeps = num_envs, torch.device(device), dt, substeps
        self.sc = S.load_scenario(scenario, device)
        self.rule = S.rules(self.sc.spec)
        self.ranges = ranges or K.ParamRanges.nominal(self.sc.spec["rig"])
        self.speed_mode, self.auto_reset, self.reset_to = speed_mode, auto_reset, reset_to
        self.act_dim = 1 if speed_mode == "human" else 2
        self.start_noise = start_noise  # half-widths: position (m, each axis), tractor yaw, hitch (rad)
        self.w = {**DEFAULT_WEIGHTS, **(weights or {})}
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(seed)
        self.params = self.ranges.sample(num_envs, self.device, self.gen)
        B, d = num_envs, self.device
        def zf(*s): return torch.zeros(B, *s, device=d)
        def zl(*s): return torch.zeros(B, *s, device=d, dtype=torch.long)
        self.state, self.time, self.hold, self.shift = zf(6), zf(), zf(), zf()
        self.gear, self.next_cp, self.pullups = zl(), zl(), zl()
        self.dir, self.run, self.want = zl(), zf(), zl()
        self.last_action = zf()
        self.min_clearance = zf()
        self.snap_state, self.snap_gear = zf(4, 6), zl(4)
        self.seg_steps, self.seg_pullups, self.rescues = zl(), zl(), zl()  # seg time = steps * dt (no float drift)
        self.encroachments, self.jackknifes = zl(), zl()
        self.contact, self.jack_on = zl().bool(), zl().bool()
        self.human = HumanSpeed(self, **(human or {}))
        self.reset()

    # ---- reset
    def reset(self, mask=None, checkpoint=None):
        """mask (B,) bool. checkpoint None -> new episode at C0 with new params; else (B,) long in 0..3, the
        snapshot to restore. Raises if a masked env has not crossed that checkpoint. A row of C0 via `checkpoint`
        restarts the same episode, with the same params, from its own C0 pose."""
        m = torch.ones(self.B, dtype=torch.bool, device=self.device) if mask is None else mask.to(self.device)
        if checkpoint is None:
            self._fresh(m)
        else:
            c = torch.as_tensor(checkpoint, device=self.device).expand(self.B)
            if bool((m & ((c < 0) | (c >= self.next_cp))).any()):
                raise ValueError("checkpoint has not been crossed")
            self._restore(m, c.clamp(0, 3))
        return self._obs()

    def _clear(self, m, fresh):
        self.hold, self.shift, self.last_action = (torch.where(m, 0., q) for q in
                                                   (self.hold, self.shift, self.last_action))
        self.dir = torch.where(m, 0, self.dir)
        self.run = torch.where(m, 0., self.run)
        self.want = torch.where(m, self.gear, self.want)
        self.seg_steps = torch.where(m, 0, self.seg_steps)
        self.seg_pullups = torch.where(m, 0, self.seg_pullups)
        self.contact, self.jack_on = self.contact & ~m, self.jack_on & ~m
        self.human.reset(m, fresh)

    def _fresh(self, m):
        new = self.ranges.sample(self.B, self.device, self.gen)
        self.params.set_where(m, new)
        st = self.sc.spec["start"]
        x, z = st["tractor_rear_axle"]
        base = torch.tensor([x, z, st["tractor_yaw"], st["hitch"], 0., 0.], device=self.device)
        nz = torch.tensor([self.start_noise[0]] * 2 + list(self.start_noise[1:]) + [0., 0.], device=self.device)
        s = base + nz * (2 * torch.rand(self.B, 6, device=self.device, generator=self.gen) - 1)
        self.state = torch.where(m[:, None], s, self.state)
        self.time = torch.where(m, 0., self.time)
        self.gear = torch.where(m, -1, self.gear)
        self.pullups = torch.where(m, 0, self.pullups)
        self.next_cp = torch.where(m, 1, self.next_cp)
        self.min_clearance = torch.where(m, torch.inf, self.min_clearance)
        self.rescues, self.encroachments, self.jackknifes = (torch.where(m, 0, q) for q in
                                                             (self.rescues, self.encroachments, self.jackknifes))
        self._clear(m, True)
        self._snapshot(m, torch.zeros_like(self.gear))

    def _snapshot(self, m, c):
        idx = torch.nn.functional.one_hot(c, 4).bool() & m[:, None]
        self.snap_state = torch.where(idx[..., None], self.state[:, None], self.snap_state)
        self.snap_gear = torch.where(idx, self.gear[:, None], self.snap_gear)

    def _restore(self, m, c):
        r = torch.arange(self.B, device=self.device)
        s = self.snap_state[r, c].clone()
        s[:, K.V] = 0
        self.state = torch.where(m[:, None], s, self.state)
        self.gear = torch.where(m, self.snap_gear[r, c], self.gear)
        self.next_cp = torch.where(m, c + 1, self.next_cp)
        self._clear(m, False)

    # ---- step
    def _potential(self, err):
        """Shaping in metres: an L-shaped route (line up at u=0, then go in) plus heading."""
        far = err["axle_u"].abs()
        depth_to_go = (self.sc.spec["checkpoints"]["C3"]["min_depth"] - err["depth"]).clamp(min=0)
        aligned = torch.exp(-(far / 2) ** 2)
        return -(far + 3 * err["theta"].abs() + depth_to_go * (0.3 + 0.7 * aligned) + 5 * (1 - aligned))

    def step(self, action):
        action = torch.as_tensor(action, device=self.device, dtype=self.state.dtype)
        if action.dim() == 1:
            action = action[:, None]
        if action.shape != (self.B, self.act_dim):
            raise ValueError(f"expected action ({self.B}, {self.act_dim}), got {tuple(action.shape)}")
        steer = action[:, 0].clamp(-1, 1)
        want = self.human() if self.speed_mode == "human" else \
            (action[:, 1] > 1 / 3).long() - (action[:, 1] < -1 / 3).long()
        self.want = want
        p, sc, spec = self.params, self.sc, self.sc.spec
        phi0 = self._potential(sc.trailer_errors(self.state, p))
        fail = torch.zeros(self.B, dtype=torch.long, device=self.device)
        pulled = torch.zeros(self.B, device=self.device)
        h = self.dt / self.substeps
        for _ in range(self.substeps):
            changing = (want != 0) & (want != self.gear)
            still = self.state[:, K.V].abs() < 0.05
            self.shift = torch.where(changing & still, self.shift + h, torch.zeros_like(self.shift))
            done_shift = changing & (self.shift >= p.shift_delay)
            self.gear = torch.where(done_shift, want, self.gear)
            go = (want != 0) & (want == self.gear)
            vt = torch.where(go, torch.where(self.gear > 0, p.creep_fwd, -p.creep_rev), 0.)
            nxt = K.advance(self.state, vt, steer, p, h)
            # an env that failed in an earlier substep stays put
            self.state = torch.where((fail > 0)[:, None], self.state, nxt)
            rects = sc.rects(self.state, p)
            clr = S.clearance(sc, rects)
            self.min_clearance = torch.minimum(self.min_clearance, clr)
            if self.rules == "terminate":
                code = torch.where(clr < 0, 2, 0)
                code = torch.where(S.outside_yard(sc, rects), 1, code)
                code = torch.where(self.state[:, K.HITCH].abs() > spec["failure"]["max_hitch"], 3, code)
                fail = torch.where(fail > 0, fail, code)
            if self.rules == "terminate":  # per substep (kept bit for bit); recover: per step, below
                pulled = pulled + self._pullup(h)
        if self.rules == "recover":  # row by row exactly as ats_bridge.scorer sees the 10 Hz states
            pulled = self._pullup(self.dt)
        self.time = self.time + self.dt
        self.seg_steps = self.seg_steps + 1
        recover = self.rules == "recover"
        if recover:
            ru = self.rule
            rects = sc.rects(self.state, p)
            enc = S.encroachment(sc, rects)
            new_enc, self.contact = enc & ~self.contact, enc
            jk = self.state[:, K.HITCH].abs() > ru["jackknife_warn"]
            new_jk, self.jack_on = jk & ~self.jack_on, jk
            self.encroachments = self.encroachments + new_enc.long()
            self.jackknifes = self.jackknifes + new_jk.long()
            fail = torch.where(S.hard_stop(sc, rects, ru["yard_margin"]), FAIL["hard_stop"], fail)

        # checkpoints, in order
        err = sc.trailer_errors(self.state, p)
        cps, ok = spec["checkpoints"], fail == 0
        target = sc.into_yaw + torch.pi
        yaw0 = spec["start"]["tractor_yaw"] + spec["start"]["hitch"]
        toward = 1 if math.remainder(target - yaw0, 2 * math.pi) >= 0 else -1
        swing = K.wrap(K.trailer_yaw(self.state) - yaw0) * toward  # only a swing toward the dock counts
        c1 = swing >= cps["C1"]["min_yaw_change"]
        c2 = (err["depth"] >= cps["C2"]["min_depth"]) & (err["rear_u"].abs() < sc.box_width / 2)
        c = cps["C3"]
        in_tol = (err["depth"] >= c["min_depth"]) & (err["depth"] <= sc.box_depth) & \
            (err["lateral"].abs() <= c["max_lateral"]) & (err["theta"].abs() <= c["max_heading"])
        stopped = self.state[:, K.V].abs() <= c["max_speed"]
        self.hold = torch.where((self.next_cp == 3) & in_tol & stopped, self.hold + self.dt, 0.)
        hit = ok & torch.where(self.next_cp == 1, c1, torch.where(self.next_cp == 2, c2,
                                                                 self.hold >= c["hold_s"] - 1e-4))
        success = hit & (self.next_cp == 3)
        self._snapshot(hit, self.next_cp.clamp(max=3))
        self.next_cp = self.next_cp + hit.long()
        self.seg_steps = torch.where(hit, 0, self.seg_steps)
        self.seg_pullups = torch.where(hit, 0, self.seg_pullups)

        truncated = ok & ~success & (self.time >= spec["failure"]["time_limit_s"] - 1e-4)
        fail = torch.where(truncated, FAIL["timeout"], fail)
        terminated = success | ~ok
        why = torch.zeros_like(fail)
        if recover:
            n_seg = math.ceil((ru["max_segment_s"] - 1e-4) / self.dt - 1e-9)  # steps: exact, also on MPS
            why = torch.where(self.seg_steps >= n_seg, RESCUE["segment_time"], why)
            why = torch.where(self.seg_pullups >= ru["max_pullups_per_segment"], RESCUE["pullups"], why)
            why = torch.where(self.state[:, K.HITCH].abs() > ru["hard_hitch"], RESCUE["hard_hitch"], why)
            why = torch.where(terminated | truncated, 0, why)
        rescued = why > 0
        terms = {
            "progress": self._potential(err) - phi0,
            "checkpoint": (hit & ~success).float(),
            "success": success.float(),
            "failure": (~ok).float(),
            "time": torch.full_like(self.time, self.dt),
            "pullup": pulled,
            "smooth": (steer - self.last_action) ** 2,
        }
        if recover:
            terms |= {"encroach": new_enc.float(), "contact": enc.float() * self.dt, "jackknife": new_jk.float(),
                      "rescue": rescued.float()}
        terms = {k: self.w[k] * t for k, t in terms.items()}
        reward = sum(terms.values())
        self.last_action = steer
        obs = self._obs(err)
        info = {"reward_terms": terms, "success": success, "failure": fail, "checkpoint": self.next_cp - 1,
                "checkpoint_hit": hit, "pullups": self.pullups.clone(), "time": self.time.clone(),
                "final_lateral": err["lateral"], "final_heading": err["theta"], "depth": err["depth"],
                "clearance": self.min_clearance.clone(), "mode": want, "final_obs": obs,
                "final_state": self.state.clone()}
        if recover:
            pts = self.penalty_points()
            final = ru["final_lateral_per_m"] * err["lateral"].abs() + ru["final_heading_per_rad"] * err["theta"].abs()
            info |= {"encroachments": self.encroachments.clone(), "jackknifes": self.jackknifes.clone(),
                     "rescued": rescued, "rescue_reason": why, "seg_pullups": self.seg_pullups.clone(),
                     "encroaching": enc, "penalty_points": pts, "score": pts + final}
            if bool(rescued.any()):
                self._restore(rescued, (self.next_cp - 1).clamp(0, 2))
                self.rescues = self.rescues + rescued.long()
                obs = self._obs()
            info["rescues"] = self.rescues.clone()
        done = terminated | truncated
        if self.auto_reset and bool(done.any()):
            back = (~ok) if self.reset_to == "checkpoint" and not recover else torch.zeros_like(done)
            last = (self.next_cp - 1).clamp(0, 2)
            self._restore(done & back, last)
            self._fresh(done & ~back)
            obs = self._obs()
        return obs, reward, terminated, truncated, info

    def _pullup(self, h):
        """Same rule as ats_bridge.scorer: PULL_DIST of travel in one direction before it counts as motion; forward
        motion after reverse motion is a pull-up. Returns the new pull-ups (B,) float."""
        v = self.state[:, K.V]
        moving, ds = v.abs() >= 0.05, v * h
        run = torch.where(self.run * ds < 0, ds, self.run + ds)
        self.run = torch.where(moving, run, self.run)
        counts = moving & (self.run.abs() >= PULL_DIST)
        new_pull = counts & (self.run > 0) & (self.dir == -1)
        self.dir = torch.where(counts, torch.sign(self.run).long(), self.dir)
        self.pullups = self.pullups + new_pull.long()
        self.seg_pullups = self.seg_pullups + new_pull.long()
        return new_pull.float()

    def penalty_points(self):
        """(B,) CDL-style penalty points so far (pull-ups, encroachments, jackknife warnings)."""
        r = self.rule
        return (r["pullup"] * self.pullups + r["encroachment"] * self.encroachments +
                r["jackknife"] * self.jackknifes).float()

    def _obs(self, err=None):
        s, p, sc = self.state, self.params, self.sc
        err = sc.trailer_errors(s, p) if err is None else err
        t = sc.box_frame(s[:, :2])
        a = K.wrap(sc.into_yaw + torch.pi - s[:, K.YAW])
        clr = S.cone_clearance(sc, sc.rects(s, p))  # the expert's input: cones only (obstacles are not observed)
        cols = [t[:, 0] / 20, t[:, 1] / 20, a.sin(), a.cos(), err["axle_u"] / 20, err["axle_depth"] / 20,
                err["theta"].sin(), err["theta"].cos(), s[:, K.HITCH].sin(), s[:, K.HITCH].cos(), s[:, K.V] / 2,
                s[:, K.STEER] / p.max_steer, self.gear.float(), err["rear_u"] / 2, err["depth"] / 20,
                clr.clamp(-1, 5) / 5, (self.next_cp == 1).float(), (self.next_cp == 2).float(),
                (self.next_cp >= 3).float(), self.time / sc.spec["failure"]["time_limit_s"],
                self.want.float()]
        return torch.stack(cols, -1)
