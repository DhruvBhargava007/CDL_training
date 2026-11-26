"""L2C coach env over any BatchedEnv (paper Alg. 1).

obs = [scenario obs, theta]; action -> lam; executed = lam * expert + (1 - lam) * learner; reward = delta theta.
The episode ends when theta changes and theta is then resampled. Base-env resets that leave theta unchanged
do not end the coach episode. ASSUMPTIONS: the raw action -> lam map and the coach time limit.

success_on: how a passed segment is judged for the skill PFA.
  "executed" (default): the base env's outcome of the blended steering, as before.
  "learner_proxy": a passed segment also needs RMS(learner - expert) over the segment <= proxy_tol, otherwise it
     counts as a failure for the PFA. The paper's index sums task reward at (state, learner action). A per-action
     task reward is not defined here, so this uses the quadratic distance to the expert, which is the Laplace
     approximation of Q* around the expert action. It is a proxy (ASSUMPTION), not a counterfactual rollout: the
     states visited are still the assisted ones. The base env's own outcome and rewards are unchanged.
A pull-up is neither a success nor a failure event.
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
                 success_on="executed", proxy_tol=0.35, **pfa_kw):
        """expert_fn: base obs (B, D) -> steering (B,) in [-1, 1]."""
        if success_on not in ("executed", "learner_proxy"):
            raise ValueError("bad success_on")
        self.success_on, self.proxy_tol = success_on, proxy_tol
        self.gap = torch.zeros(base.num_envs, 2, device=base.device)  # sum of squares, count
        self.base, self.expert_fn, self.max_steps = base, expert_fn, max_steps
        self.num_envs, self.dt, self.device = base.num_envs, base.dt, torch.device(base.device)
        self.obs_dim = base.obs_dim + 1
        self.learner = Learner(self.num_envs, self.dt, learner_params, seed, self.device)
        self.pfa = SkillPFA(self.num_envs, seed=seed + 1, device=self.device, **pfa_kw)
        self.t = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.base_obs = None
        self.direction = torch.full((self.num_envs,), -1, device=self.device)

    def _cat(self, obs):
        return torch.cat([obs, self.pfa.theta[:, None]], -1)

    def reset(self, mask=None):
        self.base_obs = self.base.reset(mask)
        self.pfa.reset(mask)
        self.direction = self.base.direction.clone()
        self.learner.reset(self.pfa.theta, mask, self.direction)
        self.gap = torch.zeros_like(self.gap) if mask is None else torch.where(mask[:, None], 0.0, self.gap)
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

    def step(self, action):
        lam = to_lambda(action.reshape(self.num_envs, -1)[:, 0])
        with torch.no_grad():
            expert = self.expert_fn(self.base_obs).clamp(-1, 1)
        human = self.learner.act(expert, self.pfa.theta, self.direction)
        executed = lam * expert + (1 - lam) * human
        self.last = {"lam": lam, "expert": expert, "learner": human, "executed": executed}
        s = self.base.step(executed[:, None])
        self.gap = self.gap + torch.stack([(human - expert) ** 2, torch.ones_like(human)], -1)
        success, failure = self._judge(s)
        before = self.pfa.theta
        reward = self.pfa.update(success, failure) - before
        self.t = self.t + 1
        terminated = reward != 0
        truncated = (self.t >= self.max_steps) & ~terminated
        self.base_obs, self.direction = s.obs, s.direction.clone()
        self._share_theta()
        base_done = s.terminated | s.truncated
        if base_done.any():
            self.learner.reset(self.pfa.theta, base_done, self.direction)
        clear = base_done | s.success | s.failure
        self.gap = torch.where(clear[:, None], 0.0, self.gap)
        final = self._cat(s.obs)  # base auto-reset is part of the coach dynamics
        done = terminated | truncated
        obs = self.reset(done) if done.any() else final
        return Step(obs, reward, terminated, truncated, final, success, failure, self.direction)
