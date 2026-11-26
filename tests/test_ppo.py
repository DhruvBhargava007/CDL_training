import torch

from rl.ppo import PPO, PPOConfig, RunningNorm, gae, load_policy
from rl.protocol import Step
from rl.toy import ToyLaneEnv

SMALL = {"actor_hidden": (32, 32), "critic_hidden": (32, 32)}


def test_gae_terminated_vs_truncated():
    r, v, nv = torch.ones(2, 1), torch.zeros(2, 1), torch.full((2, 1), 10.0)
    yes, no = torch.tensor([[True], [False]]), torch.zeros(2, 1, dtype=torch.bool)
    term, _ = gae(r, v, nv, yes, yes, 0.9, 0.95)
    trunc, _ = gae(r, v, nv, no, yes, 0.9, 0.95)
    cont, _ = gae(r, v, nv, no, no, 0.9, 0.95)
    assert torch.allclose(term[:, 0], torch.tensor([1.0, 10.0]))
    assert torch.allclose(trunc[:, 0], torch.tensor([10.0, 10.0]))
    assert torch.allclose(cont[0], torch.tensor([10 + 0.9 * 0.95 * 10]))


def test_running_norm_matches_batch_stats():
    x = torch.randn(1000, 3) * 4 + 2
    n = RunningNorm(3)
    for c in x.chunk(7):
        n.update(c)
    assert torch.allclose(n.mean, x.mean(0), atol=1e-3)
    assert torch.allclose(n.var, x.var(0, unbiased=False), rtol=1e-3)


class ConstEnv:
    """Reward 1 every step, ends every 5 steps. A time-limit end must keep the infinite-horizon value."""
    num_envs, obs_dim, act_dim, dt, device = 32, 1, 1, 0.1, torch.device("cpu")

    def __init__(self, terminal):
        self.terminal = terminal

    def reset(self, mask=None):
        if mask is None:
            self.t = torch.arange(32) % 5
        return torch.ones(32, 1)

    def step(self, a):
        self.t = self.t + 1
        d = self.t >= 5
        self.t = torch.where(d, 0, self.t)
        no, o = torch.zeros_like(d), torch.ones(32, 1)
        return Step(o, torch.ones(32), d if self.terminal else no, no if self.terminal else d, o, no, no, -torch.ones(32))


def test_value_under_truncation_and_termination():
    vals = {}
    for terminal in (False, True):
        ppo = PPO(ConstEnv(terminal), PPOConfig(gamma=0.9, lr=3e-3, target_kl=0, obs_norm=False, **SMALL))
        ppo.train(150)
        vals[terminal] = ppo.ac.value(torch.ones(1, 1)).item()
    assert abs(vals[False] - 10) < 0.5  # 1 / (1 - 0.9)
    assert vals[True] < 4.5


def test_learns_toy_and_checkpoints(tmp_path):
    cfg = PPOConfig(seed=1, **SMALL)
    ppo = PPO(ToyLaneEnv(128, seed=1), cfg)
    h = ppo.train(80)
    assert h[-1]["reward"] > 0.85 > h[0]["reward"] + 0.2
    f = tmp_path / "p.pt"
    ppo.save(f, kind="toy")
    ac, meta = load_policy(f)
    o = torch.randn(9, 2)
    assert meta == {"kind": "toy"} and torch.equal(ac.act(o), ppo.ac.act(o))
    q = PPO(ToyLaneEnv(128, seed=1), cfg)
    q.load(f)
    assert q.iteration == 80 and q.lr == ppo.lr
    q.iterate()


def test_seed_reproducible():
    def run(s):
        return PPO(ToyLaneEnv(16, seed=0), PPOConfig(seed=s, **SMALL)).train(3)[-1]["reward"]
    assert run(3) == run(3) != run(4)


def test_critic_only_iteration_keeps_actor():
    ppo = PPO(ToyLaneEnv(32, seed=0), PPOConfig(**SMALL))
    before = [p.clone() for p in ppo.ac.actor.parameters()] + [ppo.ac.log_std.clone()]
    crit = [p.clone() for p in ppo.ac.critic.parameters()]
    ppo.iterate(train_actor=False)
    assert all(torch.equal(a, b) for a, b in zip(before, [*ppo.ac.actor.parameters(), ppo.ac.log_std]))
    assert not all(torch.equal(a, b) for a, b in zip(crit, ppo.ac.critic.parameters()))


def test_bc_regularizer_pulls_toward_teacher():
    ppo = PPO(ToyLaneEnv(64, seed=0), PPOConfig(bc_coef=50.0, **SMALL))
    ppo.teacher = lambda o: torch.full((o.shape[0], 1), 0.7)
    ppo.train(30)
    assert abs(ppo.ac.act(torch.randn(16, 2)).mean().item() - 0.7) < 0.15
