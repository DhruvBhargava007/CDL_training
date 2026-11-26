"""Compact PPO for batched torch envs (see rl/protocol.py).

Defaults for nets, rollout, epochs, lr, KL, clip, GAE and grad norm follow Wang et al. (2606.25337) A.2 and
Table 1. Differences: obs normalization is available here (the paper disables it; set obs_norm=False), and
log-std is clamped (our choice, so entropy bonuses cannot grow it without bound on clamped actions).
"""
import copy
from dataclasses import asdict, dataclass

import torch
from torch import nn


@dataclass
class PPOConfig:
    rollout: int = 24
    epochs: int = 5
    minibatches: int = 4
    lr: float = 5e-4
    target_kl: float = 0.01  # <= 0 disables the adaptive learning rate
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    value_coef: float = 1.0
    entropy_coef: float = 0.0
    max_grad_norm: float = 1.0
    actor_hidden: tuple = (128, 128)
    critic_hidden: tuple = (512, 256, 128, 128)
    obs_norm: bool = True
    init_std: float = 1.0
    log_std_min: float = -4.0
    log_std_max: float = 0.7
    norm_update: bool = True  # False freezes obs normalization (e.g. after a behaviour-cloned warm start)
    bc_coef: float = 0.0  # > 0 with PPO.teacher set: MSE of the actor mean to the teacher's action (regularizer)
    seed: int = 0


class RunningNorm(nn.Module):
    def __init__(self, dim, clip=10.0):
        super().__init__()
        self.clip = clip
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))

    def update(self, x):
        x = x.reshape(-1, x.shape[-1])
        n = x.shape[0]
        d = x.mean(0) - self.mean
        tot = self.count + n
        m2 = self.var * self.count + x.var(0, unbiased=False) * n + d**2 * self.count * n / tot
        self.mean, self.var, self.count = self.mean + d * n / tot, m2 / tot, tot

    def forward(self, x):
        return ((x - self.mean) / (self.var + 1e-6).sqrt()).clamp(-self.clip, self.clip)


def mlp(sizes):
    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i + 1]))
        if i < len(sizes) - 2:
            layers.append(nn.ELU())
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim, cfg: PPOConfig):
        super().__init__()
        self.cfg = cfg
        self.norm = RunningNorm(obs_dim) if cfg.obs_norm else nn.Identity()
        self.actor = mlp((obs_dim, *cfg.actor_hidden, act_dim))
        self.critic = mlp((obs_dim, *cfg.critic_hidden, 1))
        with torch.no_grad():
            self.actor[-1].weight.mul_(0.01)
            self.actor[-1].bias.zero_()
        self.log_std = nn.Parameter(torch.full((act_dim,), cfg.init_std).log())

    def dist(self, nobs):
        std = self.log_std.clamp(self.cfg.log_std_min, self.cfg.log_std_max).exp()
        return torch.distributions.Normal(self.actor(nobs), std.expand(*nobs.shape[:-1], -1))

    def value(self, nobs):
        return self.critic(nobs).squeeze(-1)

    @torch.no_grad()
    def act(self, obs):
        """Deterministic (mean) action from raw observations."""
        return self.actor(self.norm(obs))


def gae(rewards, values, next_values, terminated, done, gamma, lam):
    """All (T, B). next_values[t] = V of the true successor (pre-reset obs when done).

    terminated stops bootstrapping; done (terminated | truncated) stops advantage propagation.
    """
    adv = torch.zeros_like(rewards)
    last = torch.zeros_like(rewards[0])
    for t in reversed(range(rewards.shape[0])):
        delta = rewards[t] + gamma * next_values[t] * (~terminated[t]).float() - values[t]
        last = delta + gamma * lam * (~done[t]).float() * last
        adv[t] = last
    return adv, adv + values


class PPO:
    def __init__(self, env, cfg: PPOConfig | None = None):
        self.env, self.cfg = env, copy.copy(cfg or PPOConfig())
        torch.manual_seed(self.cfg.seed)
        self.device = torch.device(env.device)
        self.ac = ActorCritic(env.obs_dim, env.act_dim, self.cfg).to(self.device)
        self.opt = torch.optim.Adam(self.ac.parameters(), lr=self.cfg.lr)
        self.lr = self.cfg.lr
        self.iteration = 0
        self.obs = None
        self.teacher = None  # optional fn(raw obs (B, D)) -> (B, act_dim), queried before each env step

    @torch.no_grad()
    def _collect(self):
        c, env, ac = self.cfg, self.env, self.ac
        if self.obs is None:
            self.obs = env.reset()
        keys = ("raw", "obs", "act", "logp", "mu", "std", "rew", "val", "nval", "term", "done", "teach")
        buf = {k: [] for k in keys}
        for _ in range(c.rollout):
            # the normalizer is frozen during the rollout so stored log-probs stay consistent
            nobs = ac.norm(self.obs)
            d = ac.dist(nobs)
            a = d.sample()
            teach = self.teacher(self.obs).reshape(a.shape) if self.teacher is not None else a[:, :0]
            s = env.step(a)
            row = {"raw": self.obs, "obs": nobs, "act": a, "logp": d.log_prob(a).sum(-1), "mu": d.loc,
                   "std": d.scale, "rew": s.reward, "val": ac.value(nobs),
                   "nval": ac.value(ac.norm(s.final_obs)), "term": s.terminated,
                   "done": s.terminated | s.truncated, "teach": teach}
            for k, v in row.items():
                buf[k].append(v.clone())
            self.obs = s.obs.clone()
        return {k: torch.stack(v) for k, v in buf.items()}

    def iterate(self, train_actor=True):
        """train_actor=False: critic-only update (e.g. after a behaviour-cloned warm start)."""
        c, ac = self.cfg, self.ac
        b = self._collect()
        adv, ret = gae(b["rew"], b["val"], b["nval"], b["term"], b["done"], c.gamma, c.gae_lambda)
        flat = {k: b[k].flatten(0, 1) for k in ("obs", "act", "logp", "mu", "std", "val", "teach")}
        use_bc = c.bc_coef > 0 and flat["teach"].shape[-1] > 0
        adv, ret = adv.flatten(), ret.flatten()
        n = adv.numel()
        kls = []
        for _ in range(c.epochs):
            for idx in torch.randperm(n, device=self.device).chunk(c.minibatches):
                d = ac.dist(flat["obs"][idx])
                logp = d.log_prob(flat["act"][idx]).sum(-1)
                with torch.no_grad():
                    old = torch.distributions.Normal(flat["mu"][idx], flat["std"][idx])
                    kl = torch.distributions.kl_divergence(old, d).sum(-1).mean().item()
                kls.append(kl)
                if c.target_kl > 0 and train_actor:
                    if kl > 2 * c.target_kl:
                        self.lr = max(1e-5, self.lr / 1.5)
                    elif 0 < kl < c.target_kl / 2:
                        self.lr = min(1e-2, self.lr * 1.5)
                    for g in self.opt.param_groups:
                        g["lr"] = self.lr
                a = adv[idx]
                a = (a - a.mean()) / (a.std(unbiased=False) + 1e-8)
                ratio = (logp - flat["logp"][idx]).exp()
                pg = -torch.min(ratio * a, ratio.clamp(1 - c.clip, 1 + c.clip) * a).mean()
                if not train_actor:
                    pg = pg * 0
                v, v0 = ac.value(flat["obs"][idx]), flat["val"][idx]
                vclip = v0 + (v - v0).clamp(-c.clip, c.clip)
                vloss = torch.max((v - ret[idx]) ** 2, (vclip - ret[idx]) ** 2).mean()
                ent = d.entropy().sum(-1).mean() if train_actor else 0.0
                loss = pg + c.value_coef * vloss - c.entropy_coef * ent
                if use_bc and train_actor:
                    loss = loss + c.bc_coef * ((d.loc - flat["teach"][idx]) ** 2).sum(-1).mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError("non-finite PPO loss")
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), c.max_grad_norm)
                self.opt.step()
        if c.obs_norm and c.norm_update:
            ac.norm.update(b["raw"])
        self.iteration += 1
        return {"reward": b["rew"].mean().item(), "done_rate": b["done"].float().mean().item(),
                "kl": sum(kls) / len(kls), "lr": self.lr, "vloss": vloss.item(),
                "std": ac.log_std.clamp(c.log_std_min, c.log_std_max).exp().mean().item()}

    def train(self, iterations, log_every=0):
        hist = []
        for _ in range(iterations):
            hist.append(self.iterate())
            if log_every and self.iteration % log_every == 0:
                print(self.iteration, {k: round(v, 5) for k, v in hist[-1].items()}, flush=True)
        return hist

    def save(self, path, **meta):
        torch.save({"cfg": asdict(self.cfg), "obs_dim": self.env.obs_dim, "act_dim": self.env.act_dim,
                    "model": self.ac.state_dict(), "opt": self.opt.state_dict(), "lr": self.lr,
                    "iteration": self.iteration, "rng": torch.get_rng_state(), "meta": meta}, path)

    def load(self, path):
        """Resume model, optimizer, lr and CPU RNG. Env state is not saved: the env is reset."""
        k = torch.load(path, map_location=self.device, weights_only=True)
        if (k["obs_dim"], k["act_dim"]) != (self.env.obs_dim, self.env.act_dim):
            raise ValueError("checkpoint obs/act dims do not match the env")
        self.ac.load_state_dict(k["model"])
        self.opt.load_state_dict(k["opt"])
        self.lr, self.iteration, self.obs = k["lr"], k["iteration"], None
        torch.set_rng_state(k["rng"].cpu())
        return k["meta"]


def load_policy(path, device="cpu"):
    """Frozen ActorCritic and metadata for inference."""
    k = torch.load(path, map_location=device, weights_only=True)
    ac = ActorCritic(k["obs_dim"], k["act_dim"], PPOConfig(**k["cfg"])).to(device)
    ac.load_state_dict(k["model"])
    return ac.eval().requires_grad_(False), k["meta"]
