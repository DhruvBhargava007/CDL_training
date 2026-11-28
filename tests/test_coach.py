import math
from itertools import pairwise

import numpy as np
import pytest
import torch

from deploy import blend
from deploy.belief import Likelihood, SkillBelief, fit_joint_likelihoods, fit_likelihoods
from rl.coach.baselines import mia_filter_lambda, mia_lambda, rbf_lambda
from rl.coach.env import CoachEnv, to_lambda
from rl.ppo import PPO, PPOConfig
from rl.toy import ToyLaneEnv, toy_expert


def test_rbf():
    lam = rbf_lambda(torch.linspace(-0.5, 1.5, 21))
    assert (lam.diff() <= 0).all() and lam[0] == pytest.approx(0.8) and lam[-1] == 0


def test_mia_minimal():
    h, e = torch.tensor([0.0, 0.0, -1.0]), torch.tensor([0.1, 0.8, 1.0])
    lam = mia_lambda(h, e, 0.2)
    ex = lam * e + (1 - lam) * h
    assert lam[0] == 0 and torch.allclose((ex - e).abs()[1:], torch.tensor(0.2), atol=1e-6)
    assert (mia_lambda(h, e, 0.2, torch.zeros(3, dtype=torch.bool)) == 1).all()
    lam = mia_filter_lambda(h, e, lambda s: s >= 0.39)
    assert torch.allclose(lam, torch.tensor([1.0, 0.5, 0.7]))


def test_coach_blend_reward_and_termination():
    env = CoachEnv(ToyLaneEnv(64), toy_expert)
    obs = env.reset()
    changed = 0
    for _ in range(200):
        prev = env.pfa.theta.clone()
        assert torch.equal(obs[:, -1], prev)
        s = env.step(torch.full((64, 1), 0.0))
        k = env.last
        assert torch.allclose(k["executed"], 0.5 * k["expert"] + 0.5 * k["learner"])
        assert torch.allclose(s.reward, s.final_obs[:, -1] - prev)
        assert torch.equal(s.terminated, s.reward != 0)
        assert ((s.success | s.failure) | (s.reward == 0)).all()
        keep = ~(s.terminated | s.truncated)
        assert torch.equal(s.obs[keep, -1], prev[keep])
        changed += int(s.terminated.sum())
        obs = s.obs
    assert changed > 0


def test_coach_lambda_extremes_and_truncation():
    env = CoachEnv(ToyLaneEnv(64), toy_expert, max_steps=7)
    env.reset()
    for i in range(7):
        s = env.step(torch.full((64, 1), 5.0))
        assert torch.equal(env.last["executed"], env.last["expert"])
        assert not (s.terminated & s.truncated).any()
    assert s.truncated.any()
    env.step(torch.full((64, 1), -5.0))
    assert torch.equal(env.last["executed"], env.last["learner"])


def test_coach_ppo_smoke():
    ppo = PPO(CoachEnv(ToyLaneEnv(64), toy_expert),
              PPOConfig(entropy_coef=0.1, actor_hidden=(32,), critic_hidden=(32,)))
    h = ppo.train(5)
    assert all(math.isfinite(v) for v in h[-1].values())


def test_belief_converges_and_matches_bayes():
    lik = {"C1": Likelihood(40, 10, 4.0), "C2": Likelihood(30, 10, 3.0)}
    b = SkillBelief(lik)
    prior_other = b.b["C2"].copy()
    rng = np.random.default_rng(0)
    ts = 40 - 30 * 0.7 + 4 * rng.standard_normal(60)
    for t in ts:
        b.update("C1", t)
    assert abs(b.mean("C1") - 0.7) < 0.05 and b.std("C1") < 0.05
    assert np.array_equal(prior_other, b.b["C2"])
    logp = sum(lik["C1"].log(t, b.grid) for t in ts)
    p = np.exp(logp - logp.max())
    assert np.allclose(p / p.sum(), b.b["C1"])
    c = SkillBelief(lik)
    assert c.update("C2", 8) > 0.5 > c.update("C1", 45)
    c.update("C1", 1e4)  # extreme outlier must not produce NaN
    assert np.isfinite(c.mean())
    with pytest.raises(ValueError):
        c.update("C1", float("nan"))


def test_fit_likelihoods():
    rng = np.random.default_rng(1)
    th = rng.random(600)
    seg = np.repeat(["C1", "C2"], 300)
    t = np.where(seg == "C1", 40 - 30 * th, 30 - 20 * th) + 2 * rng.standard_normal(600)
    f = fit_likelihoods(seg, th, t)
    assert abs(f["C1"].t0 - 40) < 1 and abs(f["C2"].t1 - 10) < 1 and abs(f["C1"].sigma - 2) < 0.3
    with pytest.raises(ValueError):
        fit_likelihoods(seg, th, -t, on_flat="raise")


def test_blend_rates_and_failsafe():
    st = blend.BlendState()
    out, st = blend.step(st, 0.3, 1.0, 0.0, 0.02)
    assert out == 0.3
    prev = out
    for _ in range(100):
        out, st = blend.step(st, 0.3, 1.0, 1.0, 0.02)
        assert abs(out - prev) < 0.06
        prev = out
    assert out == pytest.approx(1.0)
    lam = st.lam
    out, st = blend.step(st, 0.3, float("nan"), 1.0, 0.02)
    assert st.lam == pytest.approx(lam - 0.08) and math.isfinite(out)
    for _ in range(20):
        out, st = blend.step(st, 0.3, 1.0, 1.0, 0.02, expert_age=1.0)
    assert out == 0.3 and st.lam == 0
    out, _ = blend.step(blend.BlendState(0.5, 0.0), 0.0, 1.0, 1.0, 10.0)
    assert abs(out) <= 0.2
    assert blend.step(blend.BlendState(), -3.0, None, None, 0.02)[0] == -1.0


def test_entry_points_toy(tmp_path):
    from rl.coach import train as coach
    from rl.expert import train as expert
    small = ["--env", "toy", "--num-envs", "16", "--iters", "2", "--out"]
    expert.main(small + [str(tmp_path / "e.pt")])
    coach.main(small + [str(tmp_path / "c.pt"), "--expert", str(tmp_path / "e.pt")])
    with pytest.raises(ValueError):
        coach.main(small + [str(tmp_path / "d.pt"), "--expert", str(tmp_path / "c.pt")])


def test_dock_adapter_protocol():
    pytest.importorskip("lofisim")
    from rl.adapter import DockAdapter
    base = DockAdapter(8, reset_to="checkpoint", randomize=True)
    env = CoachEnv(base, base.planner_expert)
    obs = env.reset()
    assert obs.shape == (8, env.obs_dim) and (env.direction == -1).all()
    hits = 0
    for _ in range(400):
        s = env.step(torch.full((8, 1), 5.0))
        assert torch.isfinite(s.obs).all() and torch.isfinite(s.reward).all()
        hits += int((s.success & ~s.failure).sum())
    assert hits > 0


def test_coach_env_rfrf():
    base = ToyLaneEnv(32, flip=5)
    env = CoachEnv(base, toy_expert, max_steps=50)
    env.reset()
    seen = []
    for _ in range(40):
        used = env.direction.clone()
        assert torch.equal(used, env.base_obs[:, 2].long())  # policy observes the direction it acts in
        s = env.step(torch.full((32, 1), 5.0))
        done = s.terminated | s.truncated
        assert torch.equal(env.learner.dir[done], env.direction[done])
        assert torch.equal(env.learner.dir[~done], used[~done])
        assert torch.equal(s.direction, env.direction)
        assert torch.equal(s.reward != 0, s.terminated)
        # a direction change is no event
        assert (s.reward[~(s.success | s.failure)] == 0).all()
        assert not s.failure.any()
        seen.append(int(used[0]))
    assert sum(a != b for a, b in pairwise(seen)) >= 3


def test_success_on_learner_proxy():
    def count(mode, theta):
        env = CoachEnv(ToyLaneEnv(64), toy_expert, success_on=mode, step=0.0)
        env.reset()
        env.pfa.theta[:] = theta
        env.learner.reset(env.pfa.theta)  # the mode was drawn for the sampled theta
        ok = bad = 0
        for _ in range(60):
            s = env.step(torch.full((64, 1), 5.0))  # lam = 1: expert does all the driving
            ok, bad = ok + int(s.success.sum()), bad + int(s.failure.sum())
        return ok, bad
    assert count("executed", 0.0) == (256, 0)
    assert count("learner_proxy", 1.0) == (256, 0)
    ok, bad = count("learner_proxy", 0.0)
    assert ok + bad == 256 and bad > 200
    with pytest.raises(ValueError):
        CoachEnv(ToyLaneEnv(4), toy_expert, success_on="x")


def test_belief_pullups_and_flat_fallback():
    rng = np.random.default_rng(2)
    th = rng.random(800)
    n = rng.poisson(np.exp(1.2 - 2.0 * th))
    t = 30 - 10 * th + 12 * n + 2 * rng.standard_normal(800)
    f = fit_joint_likelihoods(["C2"] * 800, th, t, n)["C2"]
    assert abs(f.per_pullup - 12) < 0.5 and abs(f.t1 - f.t0 + 10) < 1.5
    assert abs(f.log_rate0 - 1.2) < 0.2 and abs(f.log_rate1 + 0.8) < 0.4
    plain = SkillBelief(fit_likelihoods(["C2"] * 800, th, t))
    joint = SkillBelief({"C2": f})
    # skilled driver, R/F/R/F/R: two pull-ups, otherwise quick
    for _ in range(3):
        a, b = plain.update("C2", 22 + 24), joint.update("C2", 22 + 24, pullups=2)
    assert b > a
    before = joint.b["C2"].copy()
    with pytest.raises(ValueError):
        joint.update("C2", 30)
    assert np.array_equal(before, joint.b["C2"])
    with pytest.warns(UserWarning):
        flat = fit_likelihoods(["C1"] * 800, th, 20 + 5 * th + rng.standard_normal(800))
    assert not flat["C1"].informative
    c = SkillBelief({**flat, "C2": Likelihood(40, 10, 4.0)})
    c.update("C2", 12)
    assert c.update("C1", 35) == pytest.approx(0.5) and c.mean() == c.mean("C2")


# Direction-tag blend behaviour is tested in tests/test_deploy_blend.py::test_rfrf_direction_tags_fade.


def test_dock_skill_gear_drives_both_ways():
    pytest.importorskip("lofisim")
    from rl.adapter import DockAdapter
    from rl.learner.gear import GearParams
    base = DockAdapter(16, reset_to="checkpoint", speed="skill",
                       gear_params=GearParams(position_prob=1.0, spurious_rate=0.1))
    env = CoachEnv(base, base.planner_expert)
    env.reset()
    assert base.act_dim == 1 and env.act_dim == 1
    f = torch.zeros(16, dtype=torch.long)
    last = env.direction.clone()
    for _ in range(500):
        s = env.step(torch.full((16, 1), 5.0))
        assert torch.isfinite(s.obs).all() and torch.equal(base.theta, env.pfa.theta)
        f += env.direction != last
        last = env.direction.clone()
    assert f.max() >= 3


def test_rig_mixture_covers_both_rigs_and_obs():
    pytest.importorskip("lofisim")
    from rl.adapter import DockAdapter
    from rl.rigs import RIG_28, RIG_VNL, RigMixture
    p = RigMixture().sample(4000, "cpu", torch.Generator().manual_seed(0))
    for rig in (RIG_VNL, RIG_28):
        near = (p.L1 >= rig["L1"][0]) & (p.L1 <= rig["L1"][1]) & (p.L2 >= rig["L2"][0]) & (p.L2 <= rig["L2"][1])
        assert near.float().mean() > 0.15
    assert p.L1.min() < 4.964 and p.L1.max() > 6.51 and p.hitch_offset.min() < 0.12
    assert p.hitch_offset.max() > 0.383 and p.L2.min() < 6.67 and p.L2.max() > 12.2
    rate = p.steer_rate / p.max_steer
    assert rate.min() >= 0.5 - 1e-6 and rate.max() <= 0.6 + 1e-6
    assert p.creep_rev.min() >= 0.8 and p.creep_fwd.max() <= 1.5
    ad = DockAdapter(64, rigs=True, speed="mix", seed=1)
    obs = ad.reset()
    assert obs.shape == (64, ad.env.obs_dim + 4) and torch.allclose(obs[:, -2], ad.env.params.L2)
    assert ad.use_skill.any() and (~ad.use_skill).any()
    for _ in range(30):
        s = ad.step(torch.zeros(64, 1))
        assert s.obs.shape == s.final_obs.shape == obs.shape and torch.isfinite(s.obs).all()


def test_final_obs_keeps_pre_reset_rig():
    pytest.importorskip("lofisim")
    from rl.adapter import DockAdapter
    ad = DockAdapter(16, rigs=True, speed="human")
    ad.reset()
    old = ad.env.params.L2.clone()
    ad.env.time[:] = 1e4  # force a timeout -> fresh episode with new params
    s = ad.step(torch.zeros(16, 1))
    assert s.truncated.all()
    assert torch.allclose(s.final_obs[:, -2], old) and torch.allclose(s.obs[:, -2], ad.env.params.L2)


def test_export_roundtrip_and_latency(tmp_path):
    pytest.importorskip("lofisim")
    import time as _t

    from rl.adapter import DockAdapter
    from rl.export import EXPERT_KEYS, Coach, Expert, export, obs_dict
    from rl.ppo import PPO, PPOConfig
    ad = DockAdapter(32, rigs=True, speed="mix")
    ppo = PPO(ad, PPOConfig(actor_hidden=(128, 128), critic_hidden=(32,)))
    ppo.iterate()
    ppo.save(tmp_path / "e.pt", role="expert", env="dock")
    export(tmp_path / "e.pt", tmp_path / "e.ts", "expert")
    e = Expert(tmp_path / "e.ts")
    obs = ad.reset()
    assert e.keys == list(EXPERT_KEYS) and len(EXPERT_KEYS) == obs.shape[1]
    want = ppo.ac.act(obs)[:, 0].clamp(-1, 1)
    got = torch.tensor([e(obs_dict(r)) for r in obs])
    assert torch.allclose(got, want, atol=1e-5)
    d = obs_dict(obs[0])
    t = _t.perf_counter()
    for _ in range(200):
        e(d)
    assert (_t.perf_counter() - t) / 200 < 1e-3
    env = CoachEnv(ad, lambda o: e.module(o))
    cp = PPO(env, PPOConfig(actor_hidden=(32,), critic_hidden=(32,)))
    cp.iterate()
    cp.save(tmp_path / "c.pt", role="coach", env="dock")
    export(tmp_path / "c.pt", tmp_path / "c.ts", "coach")
    c = Coach(tmp_path / "c.ts")
    o = env.reset()
    lam = 0.5 + 0.5 * cp.ac.act(o)[:, 0]
    assert abs(c(obs_dict(o[0, :-1]), float(o[0, -1])) - lam[0].clamp(0, 1).item()) < 1e-5
    with pytest.raises(KeyError):
        e({"L1": 1.0})


def test_coach_session_eval_smoke():
    pytest.importorskip("lofisim")
    from rl.coach.evaluate import session
    r = {s: session(lambda o: torch.zeros(o.shape[0]), s, n=16, budget_s=5.0) for s in ("none", "expert", "mia")}
    assert r["none"]["lam_low_theta"] == 0 and r["expert"]["lam_low_theta"] == 1
    assert all(math.isfinite(v["gain"]) for v in r.values())


def test_adapter_shaping_is_potential_based():
    pytest.importorskip("lofisim")
    from rl.adapter import DockAdapter
    g = 0.9
    ad = DockAdapter(8, rigs=True, speed="human", shaping_gamma=g)
    ad.reset()
    e = ad.env
    for _ in range(5):
        phi0 = e._potential(e.sc.trailer_errors(e.state, e.params))
        ad.step(torch.full((8, 1), 0.3))
        phi1 = e._potential(e.sc.trailer_errors(ad.last_info["final_state"], e.params))
        assert torch.allclose(ad.last_info["reward_terms"]["progress"], e.w["progress"] * (g * phi1 - phi0))


def test_rescue_is_a_failed_segment_and_continues_the_episode():
    pytest.importorskip("lofisim")
    from rl.adapter import DockAdapter
    g = 0.99
    ad = DockAdapter(4, rigs=True, speed="human", shaping_gamma=g, rules="recover")
    obs0 = ad.reset()
    e = ad.env
    start = e.state.clone()
    e.state[:2, 3] = 1.45  # rows 0, 1 past rescue.hard_hitch (80 deg): rescued to C0 this step
    phi0 = e._potential(e.sc.trailer_errors(e.state, e.params))
    s = ad.step(torch.zeros(4, 1))
    info = ad.last_info
    assert info["rescued"].tolist() == [True, True, False, False]
    assert s.failure.tolist() == [True, True, False, False] and not s.success.any()
    assert not (s.terminated | s.truncated).any()
    # the episode continues from the restored C0 pose, and final_obs is that successor (no false bootstrap)
    assert torch.allclose(e.state[:2, :4], start[:2, :4]) and torch.equal(s.final_obs, s.obs)
    keep = [i for i in range(obs0.shape[1]) if i != 19]  # attempt time (time_frac) keeps running
    assert torch.allclose(s.obs[:2, keep], obs0[:2, keep], atol=1e-5)
    # shaping is charged against the restored state, so a rescue cannot farm progress
    phi1 = e._potential(e.sc.trailer_errors(e.state, e.params))
    assert torch.allclose(info["reward_terms"]["progress"], e.w["progress"] * (g * phi1 - phi0))
    # in the coach env the rescue is a failure event for the PFA
    from rl.coach.env import CoachEnv
    env = CoachEnv(DockAdapter(4, rigs=True, speed="skill", rules="recover"), lambda o: torch.zeros(o.shape[0]))
    env.reset()
    env.base.env.state[:, 3] = 1.45
    env.step(torch.zeros(4, 1))
    assert env.base.last_info["rescued"].all()


def test_coach_hold_expected_reward_and_continuing_episodes():
    with pytest.raises(ValueError):
        CoachEnv(ToyLaneEnv(8), toy_expert, hold=5)  # held decisions need continuing episodes
    with pytest.raises(ValueError):
        CoachEnv(ToyLaneEnv(8), toy_expert, reward="x", end_on_theta_change=False)
    env = CoachEnv(ToyLaneEnv(64), toy_expert, hold=5, max_steps=50, reward="expected",
                   end_on_theta_change=False, pfa_model="guidance")
    env.reset()
    calls, sub = [], env._substep
    tot_r, events, moved = 0.0, 0, False
    for i in range(10):
        before = env.pfa.theta.clone()
        exp_sum = torch.zeros(64)
        env._substep = lambda lam, acc=exp_sum: (calls.append(lam.clone()), sub(lam),
                                                 acc.add_(env.pfa.expected))[1]
        s = env.step(torch.full((64, 1), -0.5))  # lam = 0.25
        assert torch.allclose(s.reward, exp_sum) and not s.terminated.any()
        assert env.t.max() <= 50 and (s.truncated == (i == 9)).all()
        if i < 9:  # theta evolves inside the coach episode
            moved |= not torch.equal(env.pfa.theta, before)
        tot_r += float(s.reward.sum())
        events += int((s.success | s.failure).sum())
    assert len(calls) == 50 and all(torch.allclose(c, torch.full((64,), 0.25)) for c in calls)
    assert events > 0 and tot_r != 0 and moved
    lam_seg = env.seg_lam_last[~env.seg_lam_last.isnan()]
    assert lam_seg.numel() > 0 and torch.allclose(lam_seg, torch.tensor(0.25))


def test_guidance_coach_full_assistance_teaches_nothing():
    env = CoachEnv(ToyLaneEnv(64), toy_expert, pfa_model="guidance", reward="expected", hold=3,
                   end_on_theta_change=False, max_steps=10_000)
    env.reset()
    th = env.pfa.theta.clone()
    hits = 0
    for _ in range(40):
        s = env.step(torch.full((64, 1), 5.0))  # lam = 1
        hits += int(s.success.sum())
        assert (s.reward == 0).all()
    assert hits > 0 and torch.equal(env.pfa.theta, th)
    env.step(torch.full((64, 1), -5.0))  # lam = 0: full credit, the PFA moves again eventually
    moved = False
    for _ in range(40):
        s = env.step(torch.full((64, 1), -5.0))
        moved |= bool((s.reward != 0).any())
    assert moved


def test_session_tracks_segment_lambda_and_credit():
    pytest.importorskip("lofisim")
    from rl.coach.evaluate import session
    half = lambda o: torch.zeros(o.shape[0], 1)  # raw 0 -> lam 0.5
    zero = lambda o: torch.zeros(o.shape[0])
    r = session(zero, half, n=32, budget_s=60.0, hold=10, theta_range=(0.6, 1.0))
    seg = [x for x in r["seg_lam_by_theta_bin"] if x is not None]
    assert seg and all(abs(x - 0.5) < 1e-5 for x in seg)
    e = session(zero, "expert", n=32, budget_s=60.0)
    assert e["mean_credit"] == 0 and e["gain"] == 0
    p = session(zero, "expert", n=32, budget_s=60.0, pfa_model="paper")
    assert p["mean_credit"] == 1


def test_coach_expert_feature_and_export_keep_the_contract(tmp_path):
    pytest.importorskip("lofisim")
    from rl.adapter import DockAdapter
    from rl.coach import train as coach_train
    from rl.coach.evaluate import coach_fn
    from rl.export import EXPERT_KEYS, Coach, export, load_expert_batched, obs_dict
    from rl.ppo import load_policy
    ad = DockAdapter(16, rigs=True, speed="skill")
    ppo = PPO(ad, PPOConfig(actor_hidden=(32,), critic_hidden=(16,)))
    ppo.save(tmp_path / "e.pt", role="expert", env="dock")
    export(tmp_path / "e.pt", tmp_path / "e.ts", "expert")
    coach_train.main(["--env", "dock", "--rigs", "--speed", "skill", "--num-envs", "16", "--rollout", "4",
                      "--iters", "1", "--hold", "2", "--expert-obs", "--expert", str(tmp_path / "e.ts"),
                      "--out", str(tmp_path / "c.pt")])
    ac, meta = load_policy(tmp_path / "c.pt")
    assert meta["expert_obs"] and meta["hold"] == 2 and meta["pfa_model"] == "guidance"
    assert ac.norm.mean.numel() == len(EXPERT_KEYS) + 2
    export(tmp_path / "c.pt", tmp_path / "c.ts", "coach")
    c = Coach(tmp_path / "c.ts")
    assert c.keys == list(EXPERT_KEYS) + ["theta"]  # deploy contract unchanged
    ef = load_expert_batched(tmp_path / "e.ts")
    o = torch.cat([ad.reset(), torch.rand(16, 1)], -1)
    want = to_lambda(coach_fn(ac, meta, ef)(o)[:, 0])
    got = torch.tensor([c(obs_dict(r[:-1]), float(r[-1])) for r in o])
    assert torch.allclose(got, want, atol=1e-5)
    env = CoachEnv(ad, ef, expert_obs=True, hold=2, end_on_theta_change=False)
    x = env.reset()
    assert torch.allclose(x[:, -1], ef(x[:, :-2]).clamp(-1, 1)) and torch.equal(x[:, -2], env.pfa.theta)


def test_wheel_mia_and_teacher():
    from rl.coach.baselines import wheel_mia_lambda
    from rl.coach.train import make_teacher
    from rl.export import EXPERT_KEYS
    steer, e = torch.tensor([0.0, 0.0, -1.0]), torch.tensor([0.05, 0.8, 1.0])
    th = torch.tensor([0.0, 0.5, 1.0])
    assert torch.allclose(wheel_mia_lambda(steer, e, th, 0.2), mia_lambda(steer, e, 0.2))
    lam = wheel_mia_lambda(steer, e, th, 0.2, floor0=0.5, floor_slope=1.0)
    assert lam[0] == 0.5 and lam[1] == pytest.approx(0.75) and lam[2] == pytest.approx(0.9)
    lam = wheel_mia_lambda(steer, e, th, 0.0, tol_slope=1.0)  # tol grows with theta
    assert lam[0] == 1 and lam[2] == pytest.approx(0.5)
    o = torch.zeros(3, len(EXPERT_KEYS) + 2)
    o[:, EXPERT_KEYS.index("steer")], o[:, -2], o[:, -1] = steer, th, e
    t = make_teacher("wmia:0.2,0,0,0", True)
    assert torch.allclose(to_lambda(t(o)[:, 0]), mia_lambda(steer, e, 0.2))
    with pytest.raises(ValueError):
        make_teacher("wmia:0.2,0,0,0", False)


def test_fixed_lambda_sweep_smoke(tmp_path):
    pytest.importorskip("lofisim")
    import json

    from rl.adapter import DockAdapter
    from rl.coach import sweep
    zero = tmp_path / "e.pt"
    PPO(DockAdapter(8, rigs=True), PPOConfig(actor_hidden=(8,), critic_hidden=(8,))).save(zero, role="expert",
                                                                                          env="dock")
    res = sweep.main(["--expert", str(zero), "--lams", "0,1", "--bands", "0:0.2", "--n", "8", "--budget-s", "20",
                      "--device", "cpu", "--json", str(tmp_path / "s.json")])
    assert set(res) == {"(0.0, 0.2)|0.0", "(0.0, 0.2)|1.0"}
    assert res["(0.0, 0.2)|1.0"]["gain"] == 0  # guidance PFA: full assistance teaches nothing
    with open(tmp_path / "s.json") as f:
        assert json.load(f)["args"]["pfa_model"] == "guidance"


def test_learner_obs_shows_the_command_that_is_then_blended():
    env = CoachEnv(ToyLaneEnv(32), toy_expert, learner_obs=True, end_on_theta_change=False, max_steps=10_000,
                   pfa_model="guidance", reward="expected")
    obs = env.reset()
    assert env.obs_dim == 2 + 1 + 3 and obs.shape == (32, env.obs_dim)
    for i in range(30):
        e, h = obs[:, -3].clone(), obs[:, -2].clone()
        assert torch.allclose(obs[:, -1], h - e) and torch.allclose(e, toy_expert(obs[:, :2]).clamp(-1, 1))
        s = env.step(torch.full((32, 1), 0.0))  # lam = 0.5
        assert torch.equal(env.last["learner"], h) and torch.equal(env.last["expert"], e)
        assert torch.allclose(env.last["executed"], 0.5 * e + 0.5 * h)
        obs = s.obs
    # a masked coach reset redraws only the masked envs' command and keeps the others' learner state
    keep = env.learner.noise.clone()
    before = env.pending[1].clone()
    m = torch.arange(32) < 8
    env.reset(m)
    assert torch.equal(env.pending[1][~m], before[~m]) and torch.equal(env.learner.noise[~m], keep[~m])


def test_coach_v3_train_export_and_human_key(tmp_path):
    pytest.importorskip("lofisim")
    from rl.adapter import DockAdapter
    from rl.coach import train as coach_train
    from rl.coach.evaluate import coach_fn, session
    from rl.coach.train import make_teacher
    from rl.export import EXPERT_KEYS, Coach, export, load_expert_batched, obs_dict
    from rl.ppo import load_policy
    ad = DockAdapter(16, rigs=True, speed="skill")
    PPO(ad, PPOConfig(actor_hidden=(32,), critic_hidden=(16,))).save(tmp_path / "e.pt", role="expert", env="dock")
    export(tmp_path / "e.pt", tmp_path / "e.ts", "expert")
    coach_train.main(["--env", "dock", "--rigs", "--speed", "skill", "--num-envs", "16", "--rollout", "4",
                      "--iters", "2", "--hold", "1", "--learner-obs", "--teacher", "mia:0.2", "--bc-coef", "1",
                      "--bc-iters", "1", "--expert", str(tmp_path / "e.ts"), "--out", str(tmp_path / "c.pt")])
    ac, meta = load_policy(tmp_path / "c.pt")
    assert meta["learner_obs"] and ac.norm.mean.numel() == len(EXPERT_KEYS) + 4 and meta["gear"] == "stopaware"
    export(tmp_path / "c.pt", tmp_path / "c.ts", "coach")
    c = Coach(tmp_path / "c.ts")
    assert c.needs_human and c.keys == list(EXPERT_KEYS) + ["theta", "human_steer"]
    ef = load_expert_batched(tmp_path / "e.ts")
    o = torch.cat([ad.reset(), torch.rand(16, 1), 2 * torch.rand(16, 1) - 1], -1)
    f = coach_fn(ac, meta, ef)
    assert f.wants_human
    want = to_lambda(f(o)[:, 0])
    got = torch.tensor([c(obs_dict(r[:-2]), float(r[-2]), float(r[-1])) for r in o])
    assert torch.allclose(got, want, atol=1e-5)
    with pytest.raises(KeyError):
        c(obs_dict(o[0, :-2]), 0.5)
    r = session(lambda x: torch.zeros(x.shape[0]), f, n=8, budget_s=5.0)
    assert math.isfinite(r["gain"])
    # mia teacher on [.., theta, e, h, h - e]
    t = make_teacher("mia:0.2", False, True)
    x = torch.zeros(3, len(EXPERT_KEYS) + 4)
    x[:, -3], x[:, -2] = torch.tensor([0.1, 0.8, 1.0]), torch.tensor([0.0, 0.0, -1.0])
    assert torch.allclose(to_lambda(t(x)[:, 0]), mia_lambda(x[:, -2], x[:, -3], 0.2))
    with pytest.raises(ValueError):
        make_teacher("mia:0.2", True, False)


def test_session_gear_option():
    pytest.importorskip("lofisim")
    from rl.coach.evaluate import session
    from rl.learner.gear import StopAwareGear
    z = lambda o: torch.zeros(o.shape[0])
    for g in ("stopaware", "skill"):
        assert math.isfinite(session(z, "none", n=8, budget_s=3.0, gear=g)["gain"])
    with pytest.raises(ValueError):
        session(z, "none", n=4, budget_s=1.0, gear="x")
    from rl.adapter import DockAdapter
    from rl.learner.gear import use_stop_aware
    assert isinstance(use_stop_aware(DockAdapter(2, speed="skill")).gear, StopAwareGear)
