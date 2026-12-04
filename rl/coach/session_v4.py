"""Batched coaching simulator over a learner POPULATION: base dock env + learners + skill/dependence + v4 features.

    sim = PopSim(n, expert_fn, family="train", device="mps")
    ctx = sim.observe()            # expert e, learner h, features, coach obs for the current base obs
    info = sim.apply(lam)          # blend, step the dock, skill/dependence updates, learner resets

Used by rl/coach/env_v4.py (training) and rl/coach/benchmark.py (pre/post evaluation). The base env is the study
setup of rl/coach/evaluate.py: DockAdapter(rigs=True, reset_to="checkpoint", speed="skill", rules="recover") with
the stop-aware novice gear, driven by the learner's PERFORMANCE skill theta_perf (rl.learner.population).
Skill events are the adapter's: a passed checkpoint is a success; a rescue, timeout or hard stop is a failure;
pull-ups are neither. The skill update of a segment uses the mean lam over that segment (guidance PFA credit).
"""
import torch

from rl.adapter import DockAdapter
from rl.coach.features import CoachTracker
from rl.learner.gear import use_stop_aware
from rl.learner.population import Population

PRIV_KEYS = ("theta", "theta_perf", "D", "delta", "p", "kappa", "step", "guidance", "progress_true")


class PopSim:
    def __init__(self, n, expert_fn, family="train", device="cpu", seed=0, belief_params=None,
                 block_s=2400.0, block_attempts=15, belief_noise=None, speed="skill"):
        self.base = DockAdapter(n, device=device, seed=seed, rigs=True, reset_to="checkpoint", speed=speed,
                                rules="recover")
        use_stop_aware(self.base, seed)
        self.n, self.device, self.dt = n, self.base.device, self.base.dt
        self.expert_fn = expert_fn
        self.pop = Population(n, self.dt, family, seed + 1, self.device)
        self.tracker = CoachTracker(n, belief_params, self.device, block_s, block_attempts, self.dt,
                                    belief_noise, seed + 2)
        self.block_s, self.block_attempts = block_s, block_attempts
        self.obs = self.base.reset()
        self.direction = self.base.direction.clone()
        self.pop.reset_attempt(torch.ones(n, dtype=torch.bool, device=self.device), self.direction)
        self.base.set_theta(self.pop.theta_perf)
        z = torch.zeros(n, device=self.device)
        self.seg_lam, self.seg_n = z.clone(), z.clone()  # PFA segment (includes failures)
        self.block_t, self.block_att = z.clone(), z.clone()  # true session clock
        self.learn = torch.ones(n, dtype=torch.bool, device=self.device)
        self.ctx = None

    def progress(self):
        return torch.maximum(self.block_t / self.block_s, self.block_att / self.block_attempts).clamp(0, 1)

    def new_block(self, mask, mu0, keep_belief=False):
        """Start a coaching block in masked rows (session clock, tracker counters; belief prior unless kept)."""
        self.block_t = torch.where(mask, 0.0, self.block_t)
        self.block_att = torch.where(mask, 0.0, self.block_att)
        if keep_belief:
            saved = self.tracker.belief.log_b.clone()
            self.tracker.reset_session(mask, mu0)
            self.tracker.belief.log_b = torch.where(mask[:, None], saved, self.tracker.belief.log_b)
        else:
            self.tracker.reset_session(mask, mu0)

    def new_attempt(self, mask):
        """Abort the current attempt in masked rows and start a fresh one at C0."""
        if not bool(mask.any()):
            return
        self.obs = self.base.reset(mask)
        self.direction = self.base.direction.clone()
        self.pop.reset_attempt(mask, self.direction)
        self.seg_lam = torch.where(mask, 0.0, self.seg_lam)
        self.seg_n = torch.where(mask, 0.0, self.seg_n)

    def priv(self):
        p = self.pop.p
        return torch.stack([self.pop.theta, self.pop.theta_perf, self.pop.D, p["delta"], p["p"], p["kappa"],
                            p["step"], p["guidance"].float(), self.progress()], -1)

    @torch.no_grad()
    def observe(self):
        e = self.expert_fn(self.obs).clamp(-1, 1).reshape(-1)
        h = self.pop.act(e, self.direction)
        feats = self.tracker.step(self.obs, e, h)
        self.ctx = {"obs": self.obs, "e": e, "h": h, "feats": feats, "coach_obs": torch.cat([self.obs, feats], -1)}
        return self.ctx

    @torch.no_grad()
    def apply(self, lam):
        """lam (B,) in [0, 1] for the commands of the last observe(). Returns a dict of per-row step results."""
        e, h = self.ctx["e"], self.ctx["h"]
        lam = lam.clamp(0, 1)
        self.tracker.record_lam(lam)
        s = self.base.step((lam * e + (1 - lam) * h)[:, None])
        info = self.base.last_info
        self.seg_lam, self.seg_n = self.seg_lam + lam, self.seg_n + 1
        m = self.seg_lam / self.seg_n.clamp(min=1)
        theta_before = self.pop.theta.clone()
        exp = self.pop.update(s.success, s.failure, m, learn=True)
        frozen = ~self.learn
        if bool(frozen.any()):  # tests: no learning
            self.pop.theta = torch.where(frozen, theta_before, self.pop.theta)
            exp = torch.where(frozen, 0.0, exp)
        done = s.terminated | s.truncated
        ev = s.success | s.failure
        self.seg_lam = torch.where(ev | done, 0.0, self.seg_lam)
        self.seg_n = torch.where(ev | done, 0.0, self.seg_n)
        self.block_t = self.block_t + self.dt
        self.block_att = self.block_att + done.float()
        self.direction = s.direction.clone()
        if bool(done.any()):
            self.pop.reset_attempt(done, self.direction)
        self.base.set_theta(self.pop.theta_perf)
        self.obs = s.obs
        return {"expected": exp, "done": done, "success": s.success, "failure": s.failure, "info": info,
                "attempt_success": info["success"], "lam_seg_mean": m, "event": ev}
