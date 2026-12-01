"""Coach v4 observation: history features and a recursive skill belief, computed from the observation stream ONLY.

The same code runs batched in training/benchmarking (B rows) and with B = 1 inside the deployed coach
(rl/export.py CoachV4Runtime), so training and deployment see identical features. Inputs per control tick
(dt = 0.1 s): the scenario obs (rl.export.EXPERT_KEYS order), the expert command e and the learner command h; after
the coach acts, the lam it chose. Nothing else (no simulator internals, no rescue flags) is used.

Events are read from the obs: a checkpoint pass is next_is_cK flipping to K+1; an attempt end is time_frac
dropping (new attempt). A C3 pass is credited at an attempt end when the last obs of the attempt had the trailer
rear at least C3_DEPTH m deep (the attempt ended parked in the box). Segment time = attempt time between passes
(rescues included), segment gap = RMS(h - e) over the segment's ticks, segment lam = mean lam over them.

Belief (BatchedBelief): a grid HMM over theta (one belief for all segments; the paper keeps one per gate). At each
pass: b(theta) *= N(log gap; a + b theta + c m, s) * N(log time; a' + b' theta + c' m, s') with per-segment
coefficients (fitted by deploy.belief.fit_filter from labelled data: simulated now, pilot data later), then a skill
transition b <- b K (theta moves by `step` up/down with fitted theta-linear probabilities). Prior N(mu0, prior_sd)
on the grid; deployment passes --theta-estimate as mu0. deploy.belief.SkillFilter is the numpy reference of the
same filter (tested equal).

Feature layout (FEATURE_KEYS, after the 25 EXPERT_KEYS):
  theta_mean, theta_std   belief over skill
  expert_cmd, human_cmd, human_minus_expert
  gap_ema       EMA (2 s) of |h - e|
  wrong_ema     EMA (2 s) of h steering against e (sign mismatch with |e| > 0.15)
  lam_ema       EMA (10 s) of the coach's lam
  seg_lam       mean lam over the current segment so far
  dep_proxy     EMA over finished segments (rate 0.25) of segment mean lam: a proxy for guidance dependence
  seg_time      time in the current segment / 60 s
  progress      session progress max(session time / block_s, attempts done / block_attempts), clamped to 1
  attempts_frac attempts done / block_attempts
  phase_route   1 while a route / set-up phase drives (lofisim.route; not trained yet, always 0 now)
  box_width_rel box width / 3.7 m - 1   (slot geometry; constant 0 until varied slots land)
  box_depth_rel box depth / 18 m - 1
"""
import math

import torch

FEATURE_KEYS = ("theta_mean", "theta_std", "expert_cmd", "human_cmd", "human_minus_expert", "gap_ema",
                "wrong_ema", "lam_ema", "seg_lam", "dep_proxy", "seg_time", "progress", "attempts_frac",
                "phase_route", "box_width_rel", "box_depth_rel")
# columns of the base obs (rl.export.EXPERT_KEYS / lofisim.env.OBS)
I_REAR_DEPTH, I_C1, I_C2, I_C3, I_TIME = 14, 16, 17, 18, 19
TIME_LIMIT = 300.0
C3_DEPTH = 15.0  # m, trailer rear depth that counts as "ended parked" (C3 min depth 16.5 minus a margin)
DT = 0.1
BLOCK_S, BLOCK_ATTEMPTS = 2400.0, 15
WRONG_E = 0.15
GAP_FLOOR = 0.01

# Default belief parameters: overwritten by the fitted file (data/models/deploy/coach_v4_belief.json). These
# numbers are only placeholders so the code runs before a fit.
DEFAULT_BELIEF = {
    "levels": 51, "prior_sd": 0.25, "step": 0.1,
    "up": [0.2, -0.15], "down": [0.03, 0.0],  # P(up/down) per pass = clamp(c0 + c1 theta)
    "segments": {str(k): {"gap": [-0.8, -2.0, 0.0, 0.5], "time": [3.5, -0.5, -0.2, 0.5]} for k in (1, 2, 3)},
}


def _clamp01(x):
    return x.clamp(0.0, 1.0)


class BatchedBelief:
    def __init__(self, params, num_envs, device="cpu"):
        self.p = params
        self.n, self.device = num_envs, torch.device(device)
        g = int(params["levels"])
        self.grid = torch.linspace(0, 1, g, device=self.device)
        self.log_b = torch.zeros(num_envs, g, device=self.device)
        seg = params["segments"]
        self.coef = {k: torch.tensor([seg[str(k)]["gap"], seg[str(k)]["time"]], device=self.device)
                     for k in (1, 2, 3)}
        self.K = self.kernel(params, self.grid)

    @staticmethod
    def kernel(params, grid):
        """(G, G) row-stochastic skill transition per pass."""
        g = grid.numel()
        k = round(params["step"] * (g - 1))
        up = (params["up"][0] + params["up"][1] * grid).clamp(0, 1)
        down = (params["down"][0] + params["down"][1] * grid).clamp(0, 1)
        s = (up + down).clamp(min=1.0)
        up, down = up / s, down / s
        idx = torch.arange(g, device=grid.device)
        K = torch.zeros(g, g, device=grid.device)
        K[idx, idx] += 1 - up - down
        K[idx, (idx + k).clamp(max=g - 1)] += up
        K[idx, (idx - k).clamp(min=0)] += down
        return K

    def reset(self, mask, mu0, sd=None):
        sd = self.p["prior_sd"] if sd is None else sd
        mu0 = torch.as_tensor(mu0, device=self.device, dtype=torch.float32).expand(self.n)
        lb = -0.5 * ((self.grid[None] - mu0[:, None]) / sd) ** 2
        lb = lb - torch.logsumexp(lb, 1, keepdim=True)
        self.log_b = torch.where(mask[:, None], lb, self.log_b)

    def loglik(self, seg, y_gap, y_time, lam):
        """(B, G) log-likelihood of one pass of segment seg (B,) long in 1..3."""
        out = torch.zeros_like(self.log_b)
        for k in (1, 2, 3):
            c = self.coef[k]
            m = seg == k
            if not bool(m.any()):
                continue
            mu = c[:, 0, None, None] + c[:, 1, None, None] * self.grid[None, None] + \
                c[:, 2, None, None] * lam[None, :, None]
            y = torch.stack([y_gap, y_time])[:, :, None]
            ll = (-0.5 * ((y - mu) / c[:, 3, None, None]) ** 2).sum(0)
            out = torch.where(m[:, None], ll, out)
        return out

    def update(self, mask, seg, y_gap, y_time, lam):
        if not bool(mask.any()):
            return
        lb = self.log_b + self.loglik(seg, y_gap, y_time, lam)
        lb = lb - torch.logsumexp(lb, 1, keepdim=True)
        b = lb.exp() @ self.K
        lb = b.clamp(min=1e-30).log()
        self.log_b = torch.where(mask[:, None], lb, self.log_b)

    def mean_std(self):
        b = self.log_b.exp()
        m = b @ self.grid
        v = (b * (self.grid[None] - m[:, None]) ** 2).sum(1)
        return m, v.clamp(min=0).sqrt()


class CoachTracker:
    """Batched feature tracker. step(obs, e, h) -> feature tensor (B, len(FEATURE_KEYS)); then record_lam(lam).

    reset_session(mask, mu0) starts a new coaching block (belief prior, counters). Events are detected from the obs.
    belief_noise: optional (gap_sd, time_sd) of extra Gaussian noise on the log observations (robustness tests).
    """

    def __init__(self, num_envs, belief_params=None, device="cpu", block_s=BLOCK_S, block_attempts=BLOCK_ATTEMPTS,
                 dt=DT, belief_noise=None, seed=0, box=(3.7, 18.0)):
        self.n, self.device, self.dt = num_envs, torch.device(device), dt
        self.block_s, self.block_attempts = block_s, block_attempts
        self.belief = BatchedBelief(belief_params or DEFAULT_BELIEF, num_envs, device)
        self.belief_noise = belief_noise
        self.gen = torch.Generator(self.device).manual_seed(seed)
        self.box = box
        self.phase = None  # optional (B,) route-phase flag; set by the caller when a route phase exists
        z = torch.zeros(num_envs, device=self.device)
        self.gap_ema, self.wrong_ema, self.lam_ema, self.dep = z.clone(), z.clone(), z.clone(), z.clone()
        self.seg_gap2, self.seg_lam_sum, self.seg_n, self.seg_t0 = z.clone(), z.clone(), z.clone(), z.clone()
        self.session_t, self.attempts = z.clone(), z.clone()
        self.prev = None  # previous obs (B, D)
        self.frozen = torch.zeros(num_envs, dtype=torch.bool, device=self.device)  # no belief/session updates
        self.last_e = z.clone()
        self.last_h = z.clone()
        self.reset_session(torch.ones(num_envs, dtype=torch.bool, device=self.device), 0.3)

    def reset_session(self, mask, mu0):
        self.belief.reset(mask, mu0)
        for name in ("gap_ema", "wrong_ema", "lam_ema", "dep", "seg_gap2", "seg_lam_sum", "seg_n", "session_t",
                     "attempts"):
            setattr(self, name, torch.where(mask, 0.0, getattr(self, name)))
        if self.prev is not None:
            self.seg_t0 = torch.where(mask, self.prev[:, I_TIME] * TIME_LIMIT, self.seg_t0)

    @staticmethod
    def next_index(obs):
        return (obs[:, I_C1] * 1 + obs[:, I_C2] * 2 + obs[:, I_C3] * 3).round().long()

    def _events(self, obs):
        """Compare obs with self.prev: (pass mask, segment (B,), segment time, attempt-end mask)."""
        if self.prev is None:
            z = torch.zeros(self.n, dtype=torch.bool, device=self.device)
            return z, torch.ones(self.n, dtype=torch.long, device=self.device), torch.zeros(self.n, device=self.device), z
        t_prev, t_now = self.prev[:, I_TIME] * TIME_LIMIT, obs[:, I_TIME] * TIME_LIMIT
        k_prev, k_now = self.next_index(self.prev), self.next_index(obs)
        new_attempt = t_now < t_prev - 1e-6
        passed = ~new_attempt & (k_now == k_prev + 1)
        parked = new_attempt & (k_prev == 3) & (self.prev[:, I_REAR_DEPTH] * 20 >= C3_DEPTH)
        seg = torch.where(passed, k_prev, torch.full_like(k_prev, 3))
        t_end = torch.where(passed, t_now, t_prev)
        return passed | parked, seg, (t_end - self.seg_t0).clamp(min=self.dt), new_attempt

    def step(self, obs, e, h):
        """obs (B, 25) base obs, e/h (B,) commands for this tick. Returns features (B, 16). Call record_lam next."""
        live = ~self.frozen
        ev, seg, seg_time, new_attempt = self._events(obs)
        ev, new_attempt = ev & live, new_attempt & live
        # close the segment that just ended (pass) -> belief update
        n = self.seg_n.clamp(min=1)
        y_gap = torch.log((self.seg_gap2 / n).sqrt() + GAP_FLOOR)
        y_time = torch.log(seg_time)
        m = self.seg_lam_sum / n
        if self.belief_noise is not None:
            gs, ts = self.belief_noise
            y_gap = y_gap + gs * torch.randn(self.n, generator=self.gen, device=self.device)
            y_time = y_time + ts * torch.randn(self.n, generator=self.gen, device=self.device)
        self.belief.update(ev & (self.seg_n > 0), seg, y_gap, y_time, m)
        self.dep = torch.where(ev & (self.seg_n > 0), self.dep + 0.25 * (m - self.dep), self.dep)
        t_now = obs[:, I_TIME] * TIME_LIMIT
        restart = ev | new_attempt
        self.seg_gap2, self.seg_lam_sum, self.seg_n = (torch.where(restart, 0.0, x) for x in
                                                        (self.seg_gap2, self.seg_lam_sum, self.seg_n))
        self.seg_t0 = torch.where(restart, torch.where(new_attempt, t_now * 0, t_now), self.seg_t0)
        self.attempts = self.attempts + new_attempt.float()
        # per-tick command statistics
        a_g = 1 - math.exp(-self.dt / 2.0)
        gap = (h - e).abs()
        wrong = ((h * e < 0) & (e.abs() > WRONG_E)).float()
        self.gap_ema = torch.where(live, self.gap_ema + a_g * (gap - self.gap_ema), self.gap_ema)
        self.wrong_ema = torch.where(live, self.wrong_ema + a_g * (wrong - self.wrong_ema), self.wrong_ema)
        self.seg_gap2 = torch.where(live, self.seg_gap2 + (h - e) ** 2, self.seg_gap2)
        self.session_t = torch.where(live, self.session_t + self.dt, self.session_t)
        self.prev = obs.clone()
        self.last_e, self.last_h = e, h
        return self.features(obs, e, h)

    def progress(self):
        return torch.maximum(self.session_t / self.block_s, self.attempts / self.block_attempts).clamp(0, 1)

    def features(self, obs, e, h, phase=None, box=None):
        mu, sd = self.belief.mean_std()
        n = self.seg_n
        seg_lam = torch.where(n > 0, self.seg_lam_sum / n.clamp(min=1), self.lam_ema)
        t_seg = (obs[:, I_TIME] * TIME_LIMIT - self.seg_t0).clamp(min=0) / 60
        z = torch.zeros(self.n, device=self.device)
        bw, bd = box or self.box
        cols = [mu, sd, e, h, h - e, self.gap_ema, self.wrong_ema, self.lam_ema, seg_lam, self.dep, t_seg,
                self.progress(), (self.attempts / self.block_attempts).clamp(0, 1),
                (z if self.phase is None else self.phase.float()) if phase is None else phase.float(), z + (bw / 3.7 - 1), z + (bd / 18.0 - 1)]
        return torch.stack(cols, -1)

    def record_lam(self, lam):
        live = ~self.frozen
        a = 1 - math.exp(-self.dt / 10.0)
        self.lam_ema = torch.where(live, self.lam_ema + a * (lam - self.lam_ema), self.lam_ema)
        self.seg_lam_sum = torch.where(live, self.seg_lam_sum + lam, self.seg_lam_sum)
        self.seg_n = torch.where(live, self.seg_n + 1, self.seg_n)
