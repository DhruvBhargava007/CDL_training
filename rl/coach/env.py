"""L2C coach env over any BatchedEnv (paper Alg. 1).

obs = [scenario obs, theta]; action -> lam; executed = lam * expert + (1 - lam) * learner; reward = delta theta.
ASSUMPTIONS: the raw action -> lam map and the coach time limit.

Defaults reproduce the original env (paper Alg. 1): one coach decision per base step, reward = the sampled
delta theta, and the coach episode ends when theta changes (theta is then resampled). Base-env resets that leave
theta unchanged do not end the coach episode. Options (rl/coach/train.py turns them on; see RESULTS.md):

pfa_model: "paper" or "guidance" (rl/learner/pfa.py). Under "guidance" each segment's skill update is scaled by
  the practice credit (1 - mean lam over the segment) ** kappa, so over-assisting costs learning.
hold: the coach decides every `hold` base steps and lam is held in between (a decision interval; hold = 10 at
  dt 0.1 s is 1 s). Rewards of the held steps are summed. The paper acts at every step; with an event every
  ~30-60 s that left ~1700 steps per reward. ASSUMPTION: a held lam is how a human-paced coach acts anyway, and
  deployment may still query the policy every frame (it is a function of the observation only).
reward: "sampled" (delta theta, as in the paper) or "expected": E[delta theta | event, theta, credit] from the
  PFA probabilities (Rao-Blackwellized: same expectation, much lower variance). theta itself still transitions
  stochastically in both cases.
end_on_theta_change: True (paper) ends the coach episode at a theta change. False makes coach episodes run
  max_steps with theta evolving inside them, so the return is the skill gained over the horizon (what a fixed-
  length session measures). hold > 1 requires False so episodes only end at decision boundaries.

success_on: how a passed segment is judged for the skill PFA.
  "executed" (default): the base env's outcome of the blended steering, as before.
  "learner_proxy": a passed segment also needs RMS(learner - expert) over the segment <= proxy_tol, otherwise it
     counts as a failure for the PFA. The paper's index sums task reward at (state, learner action). A per-action
     task reward is not defined here, so this uses the quadratic distance to the expert, which is the Laplace
     approximation of Q* around the expert action. It is a proxy (ASSUMPTION), not a counterfactual rollout: the
     states visited are still the assisted ones. The base env's own outcome and rewards are unchanged.
A pull-up is neither a success nor a failure event.

expert_obs: append the expert's steering command for the current obs as one more coach feature (after theta). It is
  a function of the observation, so the deployed coach keeps the same input contract (rl/export.py bakes the expert
  into the coach module). With the road-wheel angle already in the obs, it lets the coach see when the executed
  steering is drifting away from the expert's (the learner steering the wrong way) without seeing the learner.

learner_obs: the coach also observes the learner's command for the step it is about to blend, h, and h - e (implies
  expert_obs; features [theta, e, h, h - e] after the base obs). The learner's action is drawn when the obs is
  formed (before the coach acts) and then executed, exactly the order of deploy.coach.CoachSteer (human.control ->
  lam_fn(obs, h, e)) and of MIA. Deploy key: "human_steer" (rl/export.py).

Segment bookkeeping: the learner gap and the lam sum restart after every success, failure or base reset.
seg_lam_last holds the mean lam of the most recently ended segment (NaN until one ends).
"""
import torch

from rl.learner.model import Learner, LearnerParams
from rl.learner.pfa import SkillPFA
from rl.protocol import Step


def to_lambda(raw):
    return (0.5 + 0.5 * raw).clamp(0, 1)


class CoachEnv:
    act_dim = 1

    def __init__(self, base, expert_fn, learner_params: LearnerParams | None = None, max_steps=3000, seed=0,
                 success_on="executed", proxy_tol=0.35, pfa_model="paper", hold=1, reward="sampled",
                 end_on_theta_change=True, expert_obs=False, learner_obs=False, **pfa_kw):
        """expert_fn: base obs (B, D) -> steering (B,) in [-1, 1]. max_steps counts base steps."""
        if success_on not in ("executed", "learner_proxy"):
            raise ValueError("bad success_on")
        if reward not in ("sampled", "expected"):
            raise ValueError("bad reward")
        if hold < 1 or (hold > 1 and end_on_theta_change):
            raise ValueError("hold > 1 needs end_on_theta_change=False")
        self.success_on, self.proxy_tol = success_on, proxy_tol
        self.hold, self.reward_mode, self.end_on_theta_change = int(hold), reward, end_on_theta_change
        self.gap = torch.zeros(base.num_envs, 2, device=base.device)  # sum of squares, count
        self.seg_lam = torch.zeros(base.num_envs, 2, device=base.device)  # lam sum, count
        self.seg_lam_last = torch.full((base.num_envs,), float("nan"), device=base.device)
        self.base, self.expert_fn, self.max_steps = base, expert_fn, max_steps
        self.num_envs, self.dt, self.device = base.num_envs, base.dt, torch.device(base.device)
        self.learner_obs = learner_obs
        self.expert_obs = expert_obs or learner_obs
        self.obs_dim = base.obs_dim + 1 + int(self.expert_obs) + 2 * int(learner_obs)
        self.pending = None  # (expert, human) for the current base obs, when learner_obs
        self.learner = Learner(self.num_envs, self.dt, learner_params, seed, self.device)
        self.pfa = SkillPFA(self.num_envs, seed=seed + 1, device=self.device, model=pfa_model, **pfa_kw)
        self.t = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.base_obs = None
        self.direction = torch.full((self.num_envs,), -1, device=self.device)

    def _prepare(self, mask=None):
        """Draw the expert and learner commands for the current base obs (masked envs; the rest keep theirs and
        their learner state)."""
        with torch.no_grad():
            e = self.expert_fn(self.base_obs).clamp(-1, 1).reshape(-1)
        lr = self.learner
        old = (lr.noise.clone(), lr.wrong.clone(), lr.dir.clone())
        h = lr.act(e, self.pfa.theta, self.direction)
        if mask is None or self.pending is None:
            self.pending = (e, h)
            return
        lr.noise, lr.wrong, lr.dir = (torch.where(mask, n, o) for n, o in zip((lr.noise, lr.wrong, lr.dir), old))
        self.pending = (torch.where(mask, e, self.pending[0]), torch.where(mask, h, self.pending[1]))

    def _cat(self, obs):
        parts = [obs, self.pfa.theta[:, None]]
        if self.learner_obs:
            e, h = self.pending
            parts += [e[:, None], h[:, None], (h - e)[:, None]]
        elif self.expert_obs:
            with torch.no_grad():
                parts.append(self.expert_fn(obs).clamp(-1, 1).reshape(-1, 1))
        return torch.cat(parts, -1)

    def reset(self, mask=None):
        self.base_obs = self.base.reset(mask)
        self.pfa.reset(mask)
        self.direction = self.base.direction.clone()
        self.learner.reset(self.pfa.theta, mask, self.direction)
        if self.learner_obs:
            self._prepare(mask)
        if mask is None:
            self.gap, self.seg_lam = torch.zeros_like(self.gap), torch.zeros_like(self.seg_lam)
        else:
            self.gap = torch.where(mask[:, None], 0.0, self.gap)
            self.seg_lam = torch.where(mask[:, None], 0.0, self.seg_lam)
        self._share_theta()
        self.t = torch.zeros_like(self.t) if mask is None else torch.where(mask, 0, self.t)
        return self._cat(self.base_obs)

    def _share_theta(self):
        f = getattr(self.base, "set_theta", None)  # bases with a skill-dependent gear model
        if f is not None:
            f(self.pfa.theta)

    def _judge(self, s):
        if self.success_on == "executed":
            return s.success, s.failure
        good = (self.gap[:, 0] / self.gap[:, 1]).sqrt() <= self.proxy_tol
        return s.success & good, s.failure | (s.success & ~good)

    def _substep(self, lam):
        """One base step at a fixed lam. Returns (reward, base Step, judged success, judged failure)."""
        if self.learner_obs:
            expert, human = self.pending
        else:
            with torch.no_grad():
                expert = self.expert_fn(self.base_obs).clamp(-1, 1)
            human = self.learner.act(expert, self.pfa.theta, self.direction)
        executed = lam * expert + (1 - lam) * human
        self.last = {"lam": lam, "expert": expert, "learner": human, "executed": executed}
        s = self.base.step(executed[:, None])
        self.gap = self.gap + torch.stack([(human - expert) ** 2, torch.ones_like(human)], -1)
        self.seg_lam = self.seg_lam + torch.stack([lam, torch.ones_like(lam)], -1)
        success, failure = self._judge(s)
        lam_mean = self.seg_lam[:, 0] / self.seg_lam[:, 1].clamp(min=1)
        before = self.pfa.theta
        sampled = self.pfa.update(success, failure, lam_mean) - before
        reward = sampled if self.reward_mode == "sampled" else self.pfa.expected
        self.last["theta_changed"] = sampled != 0
        event = success | failure
        self.seg_lam_last = torch.where(event, lam_mean, self.seg_lam_last)
        self.t = self.t + 1
        self.base_obs, self.direction = s.obs, s.direction.clone()
        self._share_theta()
        base_done = s.terminated | s.truncated
        if base_done.any():
            self.learner.reset(self.pfa.theta, base_done, self.direction)
        if self.learner_obs:
            self._prepare()
        clear = base_done | event
        self.gap = torch.where(clear[:, None], 0.0, self.gap)
        self.seg_lam = torch.where(clear[:, None], 0.0, self.seg_lam)
        return reward, s, success, failure

    def step(self, action):
        lam = to_lambda(action.reshape(self.num_envs, -1)[:, 0])
        reward = torch.zeros(self.num_envs, device=self.device)
        success = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        failure, changed = torch.zeros_like(success), torch.zeros_like(success)
        for _ in range(self.hold):
            r, s, ok, bad = self._substep(lam)
            reward, success, failure = reward + r, success | ok, failure | bad
            changed = changed | self.last["theta_changed"]
        terminated = changed if self.end_on_theta_change else torch.zeros_like(changed)
        truncated = (self.t >= self.max_steps) & ~terminated
        final = self._cat(s.obs)  # base auto-reset is part of the coach dynamics
        done = terminated | truncated
        obs = self.reset(done) if done.any() else final
        return Step(obs, reward, terminated, truncated, final, success, failure, self.direction)
