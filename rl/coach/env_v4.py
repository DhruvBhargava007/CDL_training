"""Coach v4 training env: whole coaching blocks over a learner POPULATION, belief-based observation.

obs = [25 base obs, 16 FEATURE_KEYS (rl/coach/features.py), 9 privileged PRIV_KEYS]; the actor of
AsymActorCritic reads only the first 41 (what deployment can compute), the critic reads all 50 (true theta,
theta_perf, dependence D and its strength, PFA credit parameters, true progress): an asymmetric critic, ours.
action -> lam, every 0.1 s step (no hold); executed = lam e + (1 - lam) h. Two action spaces (decode_lam):
  "lam" (v4a): lam = 0.5 + 0.5 a (clamped). FAILED in practice: Gaussian exploration noise on lam adds help at every
     step during training, which the guidance credit charges, so PPO learns under constant spurious assistance and
     cannot represent "exactly no help while the learner is on track" (RESULTS.md, Coach v4).
  "mia_param" (v4, shipped): the coach sets the PARAMETERS of a minimal-intervention law each step,
     tol = 0.02 + 0.6 sigmoid(a0), gain = 2 sigmoid(a1), lam = clamp(gain * lam_MIA(h, e, tol)), where
     lam_MIA = max(0, 1 - tol / |h - e|) is the smallest lam keeping |executed - e| <= tol. Exploration then never
     creates help while |h - e| < tol. A zero actor output is MIA with tol = 0.32, gain 1 (the tuned baseline), so
     no behaviour cloning is needed. ASSUMPTION: ours, not the paper's (its coach outputs lam directly).

Episode = one coaching block (block_s s or block_attempts attempts, whichever first; the study's ~40 min / 15
attempts). Reward per step = reward_scale * E[delta theta] (Rao-Blackwellized guidance PFA, per-learner step size);
at the block end (terminated) a final reward -reward_scale * dep_weight * delta * D: the post-test starts at
theta_perf = theta - delta D, so the return is the retained skill gained over the block (undiscounted). Then a NEW
learner from the family starts a new block (fresh parameters, theta0, D = 0, belief prior).
Belief prior per block: with prob. 1/2 N(mu0 ~ U[0.05, 0.7], 0.25) (a guess, like --theta-estimate), else
N(theta + noise sd 0.15, sd ~ U[0.1, 0.2]) (as after an unassisted pre-test).
Initial block clocks are desynchronized so the batch covers every part of a block.
"""
import torch
from torch import nn

from rl.coach.features import FEATURE_KEYS
from rl.coach.session_v4 import PRIV_KEYS, PopSim
from rl.protocol import Step

BASE_DIM = 25
ACTOR_DIM = BASE_DIM + len(FEATURE_KEYS)
I_E, I_H = BASE_DIM + FEATURE_KEYS.index("expert_cmd"), BASE_DIM + FEATURE_KEYS.index("human_cmd")


A0_INIT_TOL = 0.32


def decode_lam(a: torch.Tensor, h: torch.Tensor, e: torch.Tensor, mode: str = "mia_param") -> torch.Tensor:
    """Raw action (B, act_dim) -> lam (B,)."""
    if mode == "lam":
        return (0.5 + 0.5 * a[:, 0]).clamp(0.0, 1.0)
    tol = 0.02 + 0.6 * torch.sigmoid(a[:, 0])
    gain = 2.0 * torch.sigmoid(a[:, 1])
    gap = (h - e).abs()
    mia = torch.where(gap > tol, 1.0 - tol / gap.clamp(min=1e-6), torch.zeros_like(gap))
    return (gain * mia).clamp(0.0, 1.0)


class CoachEnvV4:

    def __init__(self, expert_fn, num_envs=4096, device="cpu", seed=0, family="train", belief_params=None,
                 block_s=2400.0, block_attempts=15, reward_scale=10.0, dep_weight=1.0, action="mia_param",
                 task="v4", lib=None):
        self.action, self.act_dim = action, 1 if action == "lam" else 2
        if task == "v5":  # the deployed task distribution (route + varied slots), rl/coach/session_v5.py
            from rl.coach.session_v5 import PopSimV5
            self.sim = PopSimV5(num_envs, expert_fn, family, device, seed, belief_params, block_s, block_attempts,
                                lib=lib or "data/coach_v5/lib_train.pt")
        else:
            self.sim = PopSim(num_envs, expert_fn, family, device, seed, belief_params, block_s, block_attempts)
        self.num_envs, self.device, self.dt = num_envs, self.sim.device, self.sim.dt
        self.obs_dim = ACTOR_DIM + len(PRIV_KEYS)
        self.scale, self.dep_weight = reward_scale, dep_weight
        self.gen = torch.Generator(self.device).manual_seed(seed + 11)
        all_ = torch.ones(num_envs, dtype=torch.bool, device=self.device)
        self._new_block(all_)
        self.sim.block_t = block_s * torch.rand(num_envs, generator=self.gen, device=self.device)
        self.last = {}

    def _rand(self):
        return torch.rand(self.num_envs, generator=self.gen, device=self.device)

    def _new_block(self, mask):
        sim = self.sim
        sim.pop.resample(mask)
        sim.new_attempt(mask)
        guess = 0.05 + 0.65 * self._rand()
        informed = self._rand() < 0.5
        noisy = (sim.pop.theta + 0.15 * torch.randn(self.num_envs, generator=self.gen, device=self.device))
        mu0 = torch.where(informed, noisy.clamp(0, 1), guess)
        sd = torch.where(informed, 0.1 + 0.1 * self._rand(), torch.full_like(guess, 0.25))
        sim.new_block(mask, mu0)
        sim.tracker.belief.reset(mask, mu0, sd[:, None])
        sim.base.set_theta(sim.pop.theta_perf)

    def _obs(self):
        ctx = self.sim.observe()
        return torch.cat([ctx["coach_obs"], self.sim.priv()], -1)

    def reset(self, mask=None):
        if mask is not None:
            self._new_block(mask)
        self.obs = self._obs()
        return self.obs

    def step(self, action):
        c = self.sim.ctx
        lam = decode_lam(action.reshape(self.num_envs, -1), c["h"], c["e"], self.action)
        out = self.sim.apply(lam)
        reward = self.scale * out["expected"]
        end = self.sim.progress() >= 1.0
        pop = self.sim.pop
        reward = reward - torch.where(end, self.scale * self.dep_weight * pop.p["delta"] * pop.D, 0.0)
        self.last = {"lam": lam, "theta": pop.theta.clone(), "end": end}
        if bool(end.any()):
            self._new_block(end)
        obs = self._obs()
        z = torch.zeros_like(end)
        return Step(obs, reward, end, z, obs, out["success"], out["failure"], self.sim.direction)


class AsymActorCritic(nn.Module):
    """rl.ppo.ActorCritic with the actor restricted to the first actor_dim (normalized) inputs."""

    def __init__(self, obs_dim, act_dim, cfg, actor_dim=ACTOR_DIM):
        super().__init__()
        from rl.ppo import RunningNorm, mlp
        self.cfg, self.actor_dim = cfg, actor_dim
        self.norm = RunningNorm(obs_dim)
        self.actor = mlp((actor_dim, *cfg.actor_hidden, act_dim))
        self.critic = mlp((obs_dim, *cfg.critic_hidden, 1))
        with torch.no_grad():
            self.actor[-1].weight.mul_(0.01)
            self.actor[-1].bias.zero_()
        self.log_std = nn.Parameter(torch.full((act_dim,), cfg.init_std).log())

    def dist(self, nobs):
        std = self.log_std.clamp(self.cfg.log_std_min, self.cfg.log_std_max).exp()
        return torch.distributions.Normal(self.actor(nobs[..., :self.actor_dim]), std.expand(*nobs.shape[:-1], -1))

    def value(self, nobs):
        return self.critic(nobs).squeeze(-1)

    @torch.no_grad()
    def act(self, obs):
        """Deterministic raw action from raw obs: either the full (B, obs_dim) or the actor part (B, actor_dim)."""
        k = self.actor_dim
        z = (obs[..., :k] - self.norm.mean[:k]) / (self.norm.var[:k] + 1e-6).sqrt()
        return self.actor(z.clamp(-self.norm.clip, self.norm.clip))


def load_v4(path, device="cpu"):
    """(AsymActorCritic, meta) from a train_v4 checkpoint."""
    from rl.ppo import PPOConfig
    k = torch.load(path, map_location=device, weights_only=True)
    ac = AsymActorCritic(k["obs_dim"], k["act_dim"], PPOConfig(**k["cfg"]), k["meta"].get("actor_dim", ACTOR_DIM))
    ac.load_state_dict(k["model"])
    return ac.to(device).eval().requires_grad_(False), k["meta"]
