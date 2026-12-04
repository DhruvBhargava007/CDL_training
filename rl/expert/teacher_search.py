"""Privileged search teacher for the obstacle-aware expert (expert_v4b): per state, simulate candidate plans in that
exact layout over a long horizon and label the first action (steering AND direction) of the best one.

    labels = SearchTeacher(pool, f32, device)(ad, rows)      # ad: the student's ObstAdapter, rows: env indices

Plans (all continue with the base expert f32 = expert_v3_1 steering and the scripted HumanSpeed gear rule after
their first part):
  0 continue          as is
  1 pull-up now       HumanSpeed pull-forward started at once (drives forward until the trailer is clear of the
                      box mouth again), then re-back
  2 / 3 steer -/+     steering offset -0.6 / +0.6 on top of f32 for `offset_s` s, then continue
Score per plan (horizon `horizon_s` s, the attempt's own rules: rescues, time limit):
  100 docked - 100 touched an obstacle - 30 rescued - 3 pull-ups + (not docked) lofisim potential at the end (m).
The label is the first step of the best plan: steering command and the direction the plan drove (-1 / 0 / +1);
another plan than 0 only if it scores more than `margin` (5) above plan 0. The plan rollouts run in a separate ObstAdapter of len(rows) * 4 envs whose state, params, gear
and checkpoint are copied from the student's env (HumanSpeed's internal pull-up state starts fresh).
"""
import torch

from rl.expert.train_obst import N_V3, ObstAdapter

PLANS = ("continue", "pullup", "steer_minus", "steer_plus")


class SearchTeacher:
    def __init__(self, pool, f32, device, horizon_s=30.0, offset=0.6, offset_s=1.5, seed=7, margin=5.0):
        self.pool, self.f32, self.device, self.margin = pool, f32, device, margin
        self.horizon, self.offset, self.offset_s, self.seed = horizon_s, offset, offset_s, seed
        self.ad = None

    def _plan_env(self, n, delay=None):
        if self.ad is None or self.ad.num_envs != n:
            self.ad = ObstAdapter(n, self.pool, device=self.device, seed=self.seed, speed="human", steer_delay=delay)
        return self.ad

    @torch.no_grad()
    def __call__(self, ad, rows):
        """rows: (N,) long env indices of the student adapter ad. Returns dict of (N,) tensors: steer, dir
        (in {-1, 0, 1}), plan, score (N, 4)."""
        src = ad.env
        P = len(PLANS)
        N = rows.numel()
        pe = self._plan_env(N * P, getattr(ad, "delay_range", None))
        e = pe.env
        rr = rows.repeat_interleave(P)
        e.auto_reset = False
        e.set_layouts(src.layout[rr])
        pe.reset()
        e.set_layouts(None)
        if getattr(pe, "kmax", 0):  # the same steering lag and pending commands as the student's env
            pe.k, pe.dq = ad.k[rr].clone(), ad.dq[rr].clone()
            pe.fresh_q = torch.zeros_like(pe.fresh_q)
        for f in e.params.__dataclass_fields__:
            getattr(e.params, f).copy_(getattr(src.params, f)[rr])
        e.state = src.state[rr].clone()
        e.gear = src.gear[rr].clone()
        e.next_cp = src.next_cp[rr].clone()
        e.time = src.time[rr].clone()
        e.snap_state = e.state[:, None].repeat(1, 4, 1)
        e.snap_gear = e.gear[:, None].repeat(1, 4)
        plan = torch.arange(P, device=self.device).repeat(N)
        h = e.human
        sh = src.human  # the student's pull-up state (a fresh rule would forget a pull-up in progress and label
        #                 "continue" as reverse, teaching the student to abort pull-ups)
        h.pulling, h.by_hitch = sh.pulling[rr].clone(), sh.by_hitch[rr].clone()
        h.positioning, h.pos_dist = sh.positioning[rr].clone(), sh.pos_dist[rr].clone()
        h.start = sh.start[rr].clone()
        pull = plan == 1
        h.pulling = h.pulling | pull
        h.by_hitch = h.by_hitch & ~pull
        h.start = torch.where(pull[:, None], e.state[:, :2], h.start)
        obs = pe._cat(e._obs())
        B = N * P
        done = torch.zeros(B, dtype=torch.bool, device=self.device)
        succ = torch.zeros_like(done)
        touch = torch.zeros_like(done)
        resc = torch.zeros_like(done)
        pulls = torch.zeros(B, device=self.device)
        first_steer = first_dir = None
        n_off = int(self.offset_s / e.dt)
        off = torch.where(plan == 2, -self.offset, torch.where(plan == 3, self.offset, 0.0))
        for t in range(int(self.horizon / e.dt)):
            a = self.f32(obs[:, :N_V3]).reshape(-1)
            if t < n_off:
                a = a + off
            a = a.clamp(-1, 1)
            s = pe.step(a[:, None])
            info = pe.last_info
            if t == 0:
                first_steer, first_dir = a.clone(), e.want.clone()
            live = ~done
            touch |= live & (e.obstacle_clearance(e.sc.rects(e.state, e.params)) <= 0)
            resc |= live & info["rescued"].bool()
            fin = (s.terminated | s.truncated) & live
            succ |= fin & info["success"].bool()
            pulls = torch.where(live, info["pullups"].float(), pulls)
            done |= fin
            obs = s.obs
            if bool(done.all()):
                break
        pot = e._potential(e.sc.trailer_errors(e.state, e.params))
        score = 100 * succ.float() - 100 * touch.float() - 30 * resc.float() - 3 * pulls + \
            torch.where(succ, torch.zeros_like(pot), pot)
        score = score.reshape(N, P)
        best = score.argmax(1)
        # another plan only when clearly better (an avoided contact, rescue or pull-up; not end-pose noise)
        best = torch.where(score[torch.arange(N), best] > score[:, 0] + self.margin, best, torch.zeros_like(best))
        pick = torch.arange(N, device=self.device) * P + best
        return {"steer": first_steer[pick], "dir": first_dir[pick].long(), "plan": best, "score": score}


class DirOverride:
    """Wraps an env's HumanSpeed: rows with use=True take `dir` instead of the scripted gear choice."""

    def __init__(self, inner, B, device):
        self.inner = inner
        self.use = torch.zeros(B, dtype=torch.bool, device=device)
        self.dir = torch.zeros(B, dtype=torch.long, device=device)

    def __call__(self):
        h = self.inner()
        return torch.where(self.use, self.dir, h)

    def reset(self, mask, fresh):
        self.inner.reset(mask, fresh)

    def __getattr__(self, k):
        return getattr(self.inner, k)


class TriggerOverride(DirOverride):
    """Trigger-only direction: rows with use=True and dir == +1 START a HumanSpeed pull-up (as the search teacher's
    plan 1); how long it lasts, when it stops, parking and everything else stay with the scripted rule. A memoryless
    head cannot imitate the rule's pull-up hysteresis (drive forward until 14 m from where the pull-up began), so
    full override (DirOverride) aborts pull-ups early and dithers (expert_v4b, 2026-12-01: 11% on the original
    layout)."""

    def __call__(self):
        h = self.inner
        go = self.use & (self.dir == 1) & ~h.pulling & ~h.positioning
        if bool(go.any()):
            st = h.env.state
            h.start = torch.where(go[:, None], st[:, :2], h.start)
            h.by_hitch = h.by_hitch & ~go
            h.pulling = h.pulling | go
        return h()

