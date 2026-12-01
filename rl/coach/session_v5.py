"""Coaching simulator on the DEPLOYED task distribution: start anywhere -> route phase -> dock phase in a varied slot.

Same interface as rl.coach.session_v4.PopSim (observe / apply / progress / new_block / new_attempt / priv), so
rl/coach/benchmark.py and rl/coach/env_v4.py run on either task (benchmark --task v5, train_v4 --task v5).

Per attempt: an episode from a library (rl/coach/task_v5.py: layout from lofisim.slots.LayoutDist with its
obstacles, start anywhere in the yard, rig, route planned offline by lofisim.route.Planner to the layout's set-up
pose). Only episodes with a route and layouts where expert_v3 docks >= min_feasible from the set-up pose are used.
  route phase  guidance e = the route tracker's steering (rl.coach.route_batch.BatchTracker, the vectorized
               lofisim.route.Tracker); direction from the route legs (the human follows the route direction, as
               deploy.coach --direction auto). Ends at the handoff: route finished and the rig stopped -> attempt time,
               checkpoints, pull-ups and penalties restart there (as rl.expert.anywhere.run_route and deploy.dock).
               PROXY: no online replanning (deploy replans when the truck strays); a route phase longer than
               route_limit_s instead aborts the attempt (a failed segment for the skill model).
  dock phase   guidance e = expert_v3 on the 32-key observation (EXPERT_KEYS + lofisim.multi.LAYOUT_OBS); speed /
               direction from the stop-aware novice gear model driven by theta_perf, as in v4.
Skill events: the handoff is a passed segment (route), then C1, C2, C3 as before; a route abort, rescue, timeout or
hard stop is a failed segment. Pull-ups are never events. The coach features see phase_route = 1 during the route
and the slot's width / depth (FEATURE_KEYS box_width_rel / box_depth_rel).
"""
import torch

from lofisim import kinematics as K
from lofisim.multi import LayoutPool
from rl.coach.features import CoachTracker
from rl.coach.route_batch import BatchTracker, PathLibrary
from rl.expert.multi_env import MultiAdapter
from rl.learner.gear import use_stop_aware
from rl.learner.population import Population

PRIV_KEYS = ("theta", "theta_perf", "D", "delta", "p", "kappa", "step", "guidance", "progress_true")


class _RouteGear:
    """Wraps the adapter's novice gear model: rows still routing take the route direction (0 = stop)."""

    def __init__(self, inner, B, device):
        self.inner = inner
        self.routing = torch.zeros(B, dtype=torch.bool, device=device)
        self.dir = torch.zeros(B, dtype=torch.long, device=device)

    def __call__(self, theta, s):
        return torch.where(self.routing, self.dir, self.inner(theta, s))

    def reset(self, mask=None):
        self.inner.reset(mask)

    def __getattr__(self, k):
        return getattr(self.inner, k)


def load_library(path, min_feasible=0.75):
    lib = torch.load(path, weights_only=False)
    feas = lib.get("feasible")
    eps = [e for e in lib["episodes"] if e.get("path") is not None and
           (feas is None or feas[e["layout"]] >= min_feasible)]
    if not eps:
        raise ValueError(f"{path}: no usable episodes")
    return lib, eps


class PopSimV5:
    def __init__(self, n, expert_fn, family="train", device="cpu", seed=0, belief_params=None, block_s=2400.0,
                 block_attempts=15, belief_noise=None, lib="data/coach_v5/lib_train.pt", min_feasible=0.75,
                 route_limit_s=240.0):
        lib_d, eps = load_library(lib, min_feasible) if isinstance(lib, str) else lib
        self.lib_meta, self.eps = lib_d, eps
        self.device = torch.device(device)
        self.pool = LayoutPool(lib_d["specs"], self.device)
        self.base = MultiAdapter(n, self.pool, device=self.device, seed=seed, speed="skill", rigs=True,
                                 rules="recover")
        use_stop_aware(self.base, seed)
        self.gear = _RouteGear(self.base.gear, n, self.device)
        self.base.gear = self.gear
        self.n, self.dt, self.expert_fn = n, self.base.dt, expert_fn
        names = list(eps[0]["params"])
        self.pnames = names
        self.ep_params = torch.tensor([[e["params"][k] for k in names] for e in eps], device=self.device)
        self.ep_layout = torch.tensor([e["layout"] for e in eps], device=self.device)
        self.ep_start = torch.tensor([e["start"] for e in eps], device=self.device, dtype=torch.float32)
        self.paths = PathLibrary([e["path"] for e in eps], [e["params"] for e in eps], self.device)
        self.route = BatchTracker(self.paths, n, self.device)
        self.egen = torch.Generator(self.device).manual_seed(seed + 77)
        self.pop = Population(n, self.dt, family, seed + 1, self.device)
        self.tracker = CoachTracker(n, belief_params, self.device, block_s, block_attempts, self.dt,
                                    belief_noise, seed + 2)
        self.block_s, self.block_attempts, self.route_limit = block_s, block_attempts, route_limit_s
        z = torch.zeros(n, device=self.device)
        self.seg_lam, self.seg_n = z.clone(), z.clone()
        self.block_t, self.block_att = z.clone(), z.clone()
        self.route_t, self.att_route_t = z.clone(), z.clone()
        self.routing = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.learn = torch.ones(n, dtype=torch.bool, device=self.device)
        self.episode = torch.zeros(n, dtype=torch.long, device=self.device)
        self.base.reset()
        self.new_attempt(torch.ones(n, dtype=torch.bool, device=self.device))
        self.ctx = None

    # ---- episodes
    def _draw(self):
        return torch.randint(0, len(self.eps), (self.n,), device=self.device, generator=self.egen)

    def new_attempt(self, mask):
        """Start a fresh attempt (new episode: layout, start, rig, route) in masked rows."""
        if not bool(mask.any()):
            return
        env = self.base.env
        ep = torch.where(mask, self._draw(), self.episode)
        self.episode = ep
        env.set_layouts(self.ep_layout[ep])
        env.reset(mask)
        env._forced = None
        new = K.Params(**{k: self.ep_params[ep, j] for j, k in enumerate(self.pnames)})
        env.params.set_where(mask, new)
        st = self.ep_start[ep]
        env.state = torch.where(mask[:, None], st, env.state)
        env.gear = torch.where(mask, 1, env.gear)
        env._snapshot(mask, torch.zeros_like(env.gear))
        env.human.reset(mask, True)
        self.base._reset_driver(mask)
        self.route.assign(mask, ep)
        self.routing = self.routing | mask
        self.route_t = torch.where(mask, 0.0, self.route_t)
        self.att_route_t = torch.where(mask, 0.0, self.att_route_t)
        self.seg_lam = torch.where(mask, 0.0, self.seg_lam)
        self.seg_n = torch.where(mask, 0.0, self.seg_n)
        self.pop.reset_attempt(mask, self.direction)
        self.base.set_theta(self.pop.theta_perf)
        self.obs = self.base._cat(env._obs())

    @property
    def direction(self):
        return self.base.direction

    def progress(self):
        return torch.maximum(self.block_t / self.block_s, self.block_att / self.block_attempts).clamp(0, 1)

    def new_block(self, mask, mu0, keep_belief=False):
        self.block_t = torch.where(mask, 0.0, self.block_t)
        self.block_att = torch.where(mask, 0.0, self.block_att)
        saved = self.tracker.belief.log_b.clone()
        self.tracker.reset_session(mask, mu0)
        if keep_belief:
            self.tracker.belief.log_b = torch.where(mask[:, None], saved, self.tracker.belief.log_b)

    def priv(self):
        p = self.pop.p
        return torch.stack([self.pop.theta, self.pop.theta_perf, self.pop.D, p["delta"], p["p"], p["kappa"],
                            p["step"], p["guidance"].float(), self.progress()], -1)

    # ---- stepping
    @torch.no_grad()
    def observe(self):
        env = self.base.env
        st = env.state
        v = st[:, K.V].abs()
        coast = v * env.params.speed_tau + v * v / (2 * env.params.accel_max)
        steer_r, dir_r, fin_r = self.route.step(st, coast, env.params)
        arrive = self.routing & fin_r
        self.gear.dir = torch.where(arrive, 0, dir_r)
        hand = arrive & (v < 0.05)
        self._handoff_mask = hand
        if bool(hand.any()):
            self._handoff(hand)
        self.gear.routing = self.routing.clone()
        e_dock = self.expert_fn(self.obs).clamp(-1, 1).reshape(-1)
        e = torch.where(self.routing, steer_r, e_dock)
        h = self.pop.act(e, self.direction)
        t = self.tracker
        t.box = (env.width, env.depth)
        t.phase = self.routing.float()
        feats = t.step(self.obs[:, :25], e, h)
        self.ctx = {"obs": self.obs[:, :25], "obs_full": self.obs, "e": e, "h": h, "feats": feats,
                    "coach_obs": torch.cat([self.obs[:, :25], feats], -1), "routing": self.routing.clone()}
        return self.ctx

    def _handoff(self, hand):
        env = self.base.env
        env.time = torch.where(hand, 0.0, env.time)
        env.next_cp = torch.where(hand, 1, env.next_cp)
        for q in ("pullups", "seg_steps", "seg_pullups", "encroachments", "jackknifes", "rescues"):
            setattr(env, q, torch.where(hand, 0, getattr(env, q)))
        env.dir = torch.where(hand, 0, env.dir)
        env.run = torch.where(hand, 0.0, env.run)
        env.human.reset(hand, True)
        self.base._reset_driver(hand)
        env._snapshot(hand, torch.zeros_like(env.gear))
        self.routing = self.routing & ~hand
        self.att_route_t = torch.where(hand, self.route_t, self.att_route_t)
        self.obs = self.base._cat(env._obs())

    @torch.no_grad()
    def apply(self, lam):
        e, h = self.ctx["e"], self.ctx["h"]
        routing = self.ctx["routing"]
        hand = self._handoff_mask
        lam = lam.clamp(0, 1)
        self.tracker.record_lam(lam)
        env = self.base.env
        s = self.base.step((lam * e + (1 - lam) * h)[:, None])
        info = dict(self.base.last_info)
        self.route_t = torch.where(routing, self.route_t + self.dt, self.route_t)
        abort = routing & (self.route_t > self.route_limit)
        hard = routing & (info["failure"] > 0)
        rescued_route = routing & info.get("rescued", torch.zeros_like(routing))
        success = (s.success & ~routing) | hand  # the handoff passes the route segment
        failure = (s.failure & ~routing) | abort | hard | rescued_route
        if bool(routing.any()):  # no checkpoints, time limit or rescue counters while routing (run_route)
            r = routing & ~(s.terminated | s.truncated)
            env.next_cp = torch.where(r, 1, env.next_cp)
            env.hold = torch.where(r, 0.0, env.hold)
            env.time = torch.where(r, 0.0, env.time)
            for q in ("seg_steps", "seg_pullups", "pullups"):
                setattr(env, q, torch.where(r, 0, getattr(env, q)))
        self.seg_lam, self.seg_n = self.seg_lam + lam, self.seg_n + 1
        m = self.seg_lam / self.seg_n.clamp(min=1)
        theta_before = self.pop.theta.clone()
        exp = self.pop.update(success, failure, m, learn=True)
        frozen = ~self.learn
        if bool(frozen.any()):
            self.pop.theta = torch.where(frozen, theta_before, self.pop.theta)
            exp = torch.where(frozen, 0.0, exp)
        done = s.terminated | s.truncated | abort
        ev = success | failure
        self.seg_lam = torch.where(ev | done, 0.0, self.seg_lam)
        self.seg_n = torch.where(ev | done, 0.0, self.seg_n)
        self.block_t = self.block_t + self.dt
        self.block_att = self.block_att + done.float()
        att_success = info["success"] & ~routing
        info["success"] = att_success
        rt = torch.where(routing, self.route_t, self.att_route_t)
        info["time"] = info["time"] + rt
        info["route_time"] = rt
        info["route_abort"] = abort
        self.obs = s.obs
        if bool(done.any()):
            self.new_attempt(done)
        self.base.set_theta(self.pop.theta_perf)
        return {"expected": exp, "done": done, "success": success, "failure": failure, "info": info,
                "attempt_success": att_success, "lam_seg_mean": m, "event": ev}
