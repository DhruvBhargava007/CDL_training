"""Coach v4: learner population, belief (torch vs numpy), feature tracker events, training env, benchmark, export."""
import json
import types

import numpy as np
import pytest
import torch

from deploy.belief import SkillFilter, fit_filter
from rl.coach.features import (
    DEFAULT_BELIEF,
    FEATURE_KEYS,
    I_C1,
    I_C2,
    I_C3,
    I_REAR_DEPTH,
    I_TIME,
    BatchedBelief,
    CoachTracker,
)
from rl.learner.population import FAMILIES, HELD_OUT, Population, sample


def test_families_sample_in_range_and_held_out_differ():
    g = torch.Generator().manual_seed(0)
    for name, f in FAMILIES.items():
        d = sample(name, 500, g)
        lo, hi = f["theta0"]
        assert ((d["theta0"] >= lo) & (d["theta0"] <= hi)).all()
        lo, hi = f["lag"]
        assert ((d["lag"] >= lo) & (d["lag"] <= hi)).all()
    assert all(FAMILIES[h] != FAMILIES["indist"] for h in HELD_OUT)
    assert sample("train", 100, g)["lag"].max() == 0 and sample("lag", 100, g)["lag"].min() >= 3
    assert (sample("paper", 100, g)["guidance"] == 0).all()


def test_population_noise_falls_with_skill_and_dependence_hurts_performance():
    pop = Population(4000, 0.1, "indist", seed=1)
    e = torch.zeros(4000)
    gaps = {}
    for th in (0.0, 1.0):
        pop.theta = torch.full((4000,), th)
        pop.reset_attempt(torch.ones(4000, dtype=torch.bool), torch.full((4000,), -1))
        gaps[th] = torch.stack([pop.act(e, torch.full((4000,), -1)).abs() for _ in range(50)]).mean()
    assert gaps[0.0] > 5 * gaps[1.0]
    pop.theta = torch.full((4000,), 0.5)
    pop.p["delta"] = torch.full((4000,), 0.3)
    pop.D = torch.ones(4000)
    assert torch.allclose(pop.theta_perf, torch.full((4000,), 0.2))
    # D follows the segment mean lam and decays in unassisted segments; theta frozen with learn=False
    ev = torch.ones(4000, dtype=torch.bool)
    pop.update(ev, ~ev, torch.zeros(4000), learn=False)
    assert torch.allclose(pop.D, 1 - pop.p["eta"]) and torch.allclose(pop.theta, torch.full((4000,), 0.5))


def test_population_credit_and_paper_family():
    pop = Population(1000, 0.1, "indist", seed=2)
    ok = torch.ones(1000, dtype=torch.bool)
    up, down = pop.probs(ok, ~ok, torch.ones(1000))
    assert (up == 0).all() and (down == 0).all()  # full help teaches nothing (guidance PFA)
    paper = Population(1000, 0.1, "paper", seed=2)
    a = paper.probs(ok, ~ok, torch.ones(1000))[0]
    b = paper.probs(ok, ~ok, torch.zeros(1000))[0]
    assert torch.equal(a, b) and (a > 0).all()


def test_population_lag_delays_the_expert():
    pop = Population(8, 0.1, "lag", seed=3)
    pop.theta = torch.ones(8)
    pop.p["sig_scale"] = torch.zeros(8)
    pop.reset_attempt(torch.ones(8, dtype=torch.bool), torch.full((8,), -1))
    outs = [pop.act(torch.full((8,), float(t) / 20), torch.full((8,), -1)) for t in range(12)]
    lag = pop.p["lag"]
    got = outs[-1]
    want = (11 - lag).float() / 20
    assert torch.allclose(got, want, atol=0.05)


def test_batched_belief_matches_numpy_reference():
    p = DEFAULT_BELIEF
    rng = np.random.default_rng(0)
    bb = BatchedBelief(p, 3)
    bb.reset(torch.ones(3, dtype=torch.bool), torch.tensor([0.2, 0.5, 0.8]))
    refs = [SkillFilter(p, mu0) for mu0 in (0.2, 0.5, 0.8)]
    for _ in range(6):
        seg = torch.tensor(rng.integers(1, 4, 3))
        gap = torch.tensor(rng.uniform(0.02, 0.6, 3), dtype=torch.float32)
        tim = torch.tensor(rng.uniform(5, 80, 3), dtype=torch.float32)
        lam = torch.tensor(rng.uniform(0, 0.8, 3), dtype=torch.float32)
        bb.update(torch.ones(3, dtype=torch.bool), seg, torch.log(gap + 0.01), torch.log(tim), lam)
        for i, f in enumerate(refs):
            f.update(int(seg[i]), float(gap[i]), float(tim[i]), float(lam[i]))
    m, s = bb.mean_std()
    assert np.allclose(m.numpy(), [f.mean() for f in refs], atol=1e-4)
    assert np.allclose(s.numpy(), [f.std() for f in refs], atol=1e-4)


def test_fit_filter_recovers_and_belief_converges():
    rng = np.random.default_rng(1)
    rows = []
    for _ in range(3000):
        th, lam, k = rng.uniform(), rng.uniform(0, 0.8), int(rng.integers(1, 4))
        gap = np.exp(-1.0 - 2.5 * th + 0.5 * lam + 0.3 * rng.normal()) - 0.01
        t = np.exp(3.5 - 0.6 * th - 0.2 * lam + 0.3 * rng.normal())
        rows.append({"segment": k, "theta": th, "lam": lam, "gap_rms": max(gap, 0.0), "time_s": t})
    p = fit_filter(rows, [(0.3, 0.4)] * 30 + [(0.3, 0.3)] * 70)
    g = p["segments"]["2"]["gap"]
    assert g[1] == pytest.approx(-2.5, abs=0.15) and g[3] == pytest.approx(0.3, abs=0.05)
    assert p["up"][0] == pytest.approx(0.3, abs=0.05 + 0.3 * abs(p["up"][1]))
    p["up"], p["down"] = [0.0, 0.0], [0.0, 0.0]  # static skill: the belief must concentrate on it
    f = SkillFilter(p, 0.5)
    for _ in range(40):
        lam = 0.3
        f.update(2, np.exp(-1.0 - 2.5 * 0.8 + 0.5 * lam + 0.3 * rng.normal()) - 0.01,
                 np.exp(3.5 - 0.6 * 0.8 - 0.2 * lam + 0.3 * rng.normal()), lam)
    assert f.mean() == pytest.approx(0.8, abs=0.07) and f.std() < 0.05


def _obs(next_cp, t, depth=0.0):
    o = torch.zeros(1, 25)
    o[0, I_C1], o[0, I_C2], o[0, I_C3] = float(next_cp == 1), float(next_cp == 2), float(next_cp >= 3)
    o[0, I_TIME], o[0, I_REAR_DEPTH] = t / 300, depth / 20
    return o


def test_tracker_detects_passes_and_attempt_ends_from_obs_only():
    tr = CoachTracker(1, DEFAULT_BELIEF)
    seen = []
    orig = tr.belief.update

    def spy(mask, seg, y_gap, y_time, lam):
        if bool(mask.any()):
            seen.append((int(seg[0]), round(float(y_time.exp()[0]), 1), round(float(lam[0]), 3)))
        orig(mask, seg, y_gap, y_time, lam)
    tr.belief.update = spy
    seq = [(1, t) for t in np.arange(0, 20, 0.1)] + [(2, t) for t in np.arange(20, 50, 0.1)] + \
          [(3, t) for t in np.arange(50, 90, 0.1)]
    for k, t in seq:
        f = tr.step(_obs(k, t, depth=17.0 if k == 3 and t > 80 else 0.0), torch.tensor([0.2]), torch.tensor([0.0]))
        tr.record_lam(torch.tensor([0.5]))
    tr.step(_obs(1, 0.0), torch.tensor([0.0]), torch.tensor([0.0]))  # next attempt: the parked C3 counts
    assert [s[0] for s in seen] == [1, 2, 3]
    assert seen[0][1] == pytest.approx(20, abs=0.15) and seen[1][1] == pytest.approx(30, abs=0.15)
    assert all(s[2] == pytest.approx(0.5) for s in seen)
    assert float(tr.attempts[0]) == 1 and f.shape == (1, len(FEATURE_KEYS))
    # an attempt that times out before C3 is not a C3 pass
    for t in np.arange(0, 30, 0.1):
        tr.step(_obs(3, t), torch.tensor([0.0]), torch.tensor([0.0]))
        tr.record_lam(torch.tensor([0.0]))
    tr.step(_obs(1, 0.0), torch.tensor([0.0]), torch.tensor([0.0]))
    assert len(seen) == 3 and float(tr.attempts[0]) == 2


def _expert(obs):
    return -obs[:, 11] * 0.5  # cheap stand-in: steer against the current wheel angle


def test_coach_env_v4_block_end_reward_and_shapes():
    from rl.coach.env_v4 import ACTOR_DIM, CoachEnvV4
    env = CoachEnvV4(_expert, 32, "cpu", 0, block_s=3.0, block_attempts=15, action="lam")
    obs = env.reset()
    assert obs.shape == (32, env.obs_dim) and ACTOR_DIM == 41
    ended = 0
    for _ in range(40):
        pop = env.sim.pop
        pen = (pop.p["delta"] * pop.D).clone()
        s = env.step(torch.full((32, 1), 1.0))  # lam = 1 every step
        assert torch.equal(env.last["lam"], torch.ones(32))  # action="lam" here
        if s.terminated.any():
            # lam = 1: no learning (guidance credit 0); only the dependence penalty at the block end
            assert torch.allclose(s.reward[s.terminated], -10 * pen[s.terminated], atol=1e-6)
            ended += int(s.terminated.sum())
    assert ended >= 32


def test_benchmark_smoke(tmp_path):
    from rl.coach import benchmark as bm
    a = types.SimpleNamespace(device="cpu", seed=0, block_s=5.0, block_attempts=15, n_test=1, rbf=(0.8, 0.2, 1.0),
                              mia_tol=0.1, fade_k=1.0, extra_mia=[], extra_fade=[], extra_rbf=[], prior_mu=0.3,
                              const_theta=0.5, max_s=40.0)
    S = bm.scheme_table(a)
    res = bm.run(_expert, S, {"indist": 4, "lag": 2}, a, DEFAULT_BELIEF, log=lambda m: None)
    assert res["rows"] == 6 * len(S)
    th = res["theta0"]
    n = 4
    first = th[:n]
    for si in range(1, len(S)):  # same learners for every scheme (common random numbers)
        assert np.allclose(th[si * n:(si + 1) * n], first)
    table = bm.summarize(res)
    assert set(table) == {"indist", "lag"} and "mia" in table["indist"]
    json.dumps(table)


def test_v4_export_runtime_matches_tracker(tmp_path):
    from rl.coach.env_v4 import AsymActorCritic, CoachEnvV4, decode_lam
    from rl.export import EXPERT_KEYS, Coach, export_v4
    from rl.ppo import PPO, PPOConfig
    env = CoachEnvV4(_expert, 8, "cpu", 0)
    ppo = PPO(env, PPOConfig(rollout=4, minibatches=1, epochs=1))
    ppo.ac = AsymActorCritic(env.obs_dim, env.act_dim, ppo.cfg)
    ppo.opt = torch.optim.Adam(ppo.ac.parameters(), 1e-3)
    ppo.iterate()
    ck = tmp_path / "c4.pt"
    ppo.save(str(ck), role="coach", version=4, actor_dim=41, expert="x", belief="y", action="mia_param")
    exp = torch.jit.script(_ExpertMod())
    ets = tmp_path / "e.ts"
    torch.jit.save(exp, str(ets))
    bj = tmp_path / "b.json"
    bj.write_text(json.dumps(DEFAULT_BELIEF))
    spec = export_v4(str(ck), str(tmp_path / "c4.ts"), str(ets), str(bj))
    assert spec["keys"][-2:] == ["theta", "human_steer"] and spec["stateful"]
    c = Coach(str(tmp_path / "c4.ts"))
    assert c.needs_human
    ref = CoachTracker(1, DEFAULT_BELIEF)
    ref.reset_session(torch.ones(1, dtype=torch.bool), 0.4)
    rng = np.random.default_rng(0)
    for i in range(30):
        x = torch.tensor(rng.normal(size=(1, 25)), dtype=torch.float32)
        x[0, I_TIME] = i * 0.1 / 300
        h = float(rng.uniform(-1, 1))
        lam = c({k: float(v) for k, v in zip(EXPERT_KEYS, x[0])}, 0.4, h)
        e = _expert(x)
        f = ref.step(x, e, torch.tensor([h]))
        want = float(decode_lam(ppo.ac.act(torch.cat([x, f], -1)), torch.tensor([h]), e)[0])
        ref.record_lam(torch.tensor([want]))
        assert lam == pytest.approx(want, abs=1e-5)
    with pytest.raises(KeyError):
        c({k: 0.0 for k in EXPERT_KEYS}, 0.4)


class _ExpertMod(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return -x[:, 11] * 0.5


def test_mia_param_action_is_mia_at_zero_and_never_helps_on_track():
    from rl.coach.baselines import mia_lambda
    from rl.coach.env_v4 import decode_lam
    h, e = torch.linspace(-1, 1, 41), torch.zeros(41)
    lam = decode_lam(torch.zeros(41, 2), h, e)
    assert torch.allclose(lam, mia_lambda(h, e, 0.32), atol=1e-6)
    a = torch.randn(41, 2) * 3
    lam = decode_lam(a, torch.full((41,), 0.01), torch.zeros(41))  # on track: |h - e| < min tol 0.02
    assert (lam == 0).all()
