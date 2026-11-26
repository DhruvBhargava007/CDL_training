import torch

from rl.learner import fit
from rl.learner.gear import GearParams, GearSignals, SkillGear
from rl.learner.model import Learner, LearnerParams, NoiseParams
from rl.learner.pfa import STEP, SkillPFA, rates, sample_params, transition


def rollout(lrn, theta, expert):
    lrn.reset(theta)
    return torch.stack([lrn.act(e, theta) for e in expert.T], 1)


def test_noise_and_wrong_way_fall_with_skill():
    n = 2000
    e = torch.full((n, 40), 0.5)
    stats = []
    for th in (0.0, 0.5, 1.0):
        a = rollout(Learner(n, 0.1), torch.full((n,), th), e)
        stats.append(((a - e).abs().mean().item(), (a < 0).float().mean().item()))
        assert a.abs().max() <= 1
    assert stats[0][0] > stats[1][0] > stats[2][0] and stats[0][1] > stats[1][1] > stats[2][1]
    assert stats[2][1] == 0


def test_wrong_way_by_direction_and_noise_correlated():
    n, dt = 4000, 0.1
    p = LearnerParams(rev=NoiseParams(sigma_novice=0.1, wrong_novice=0.99),
                      fwd=NoiseParams(sigma_novice=0.1, wrong_novice=0.0))
    lrn = Learner(n, dt, p)
    th = torch.zeros(n)
    lrn.reset(th)
    fwd = lrn.act(torch.full((n,), 0.6), th, torch.ones(n))
    rev = lrn.act(torch.full((n,), 0.6), th, -torch.ones(n))
    assert fwd.mean() > 0.5 and rev.mean() < -0.5
    x = lrn.noise.clone()
    lrn.act(th, th)
    assert abs(torch.corrcoef(torch.stack([x, lrn.noise]))[0, 1] - torch.exp(torch.tensor(-0.2))) < 0.04


def test_pfa_trends_bounds_and_randomization():
    p = sample_params(500)
    grid = torch.linspace(0, 1, 11)
    a, b, f = rates(grid[None], p[:, None, :])
    assert (a.diff(dim=1) <= 1e-6).all() and (b.diff(dim=1) <= 1e-6).all() and (f.diff(dim=1) >= -1e-6).all()
    assert (a + b <= 1 + 1e-6).all() and p.std(0).min() > 0
    pfa = SkillPFA(300)
    old = pfa.params.clone()
    for i in range(200):
        s = torch.rand(300) < 0.5
        th = pfa.update(s, ~s)
        assert ((th >= 0) & (th <= 1)).all()
    m = torch.arange(300) < 100
    pfa.reset(m)
    assert torch.equal(pfa.params[100:], old[100:]) and not torch.equal(pfa.params[:100], old[:100])


def test_pfa_empirical_probabilities():
    n = 200_000
    p = torch.tensor([5.0, 0.4, 6.0, -0.1, 5.0, 0.8]).expand(n, 6)
    th = torch.full((n,), 0.3)
    yes, no = torch.ones(n, dtype=torch.bool), torch.zeros(n, dtype=torch.bool)
    a, b, f = (x[0].item() for x in rates(th, p))
    d = transition(th, yes, no, p, torch.rand(n)) - th
    assert abs((d > 0).float().mean() - a) < 0.01 and abs((d < 0).float().mean() - b) < 0.01
    d = transition(th, no, yes, p, torch.rand(n)) - th
    assert abs((d > 0).float().mean() - f) < 0.01 and (d >= 0).all()
    assert torch.equal(transition(th, no, no, p, torch.rand(n)), th)


def test_fit_learner_recovers_synthetic():
    torch.manual_seed(0)
    n, T, dt = 300, 100, 0.1
    true = NoiseParams(sigma_novice=0.3, sigma_expert=0.05, tau_noise=0.4, wrong_novice=0.4)
    th = torch.rand(n)
    e = 0.5 * torch.sin(torch.arange(T) * 0.15 + 6.28 * torch.rand(n, 1))
    a = rollout(Learner(n, dt, LearnerParams(rev=true), seed=5), th, e)
    p, _ = fit.fit_learner(e, a, th, dt)
    assert abs(p.sigma_novice - 0.3) < 0.04 and abs(p.sigma_expert - 0.05) < 0.02
    assert abs(p.tau_noise - 0.4) < 0.1 and abs(p.wrong_novice - 0.4) < 0.08
    assert abs(p.tau_wrong - 1.5) < 0.4


def synth(n, K, true, sigma, seed):
    g = torch.Generator().manual_seed(seed)
    th = torch.randint(0, 11, (n,), generator=g) * STEP
    ths, succ = [], []
    for _ in range(K):
        s = torch.rand(n, generator=g) < 0.4 + 0.5 * th
        ths.append(th)
        succ.append(s)
        th = transition(th, s, ~s, true.expand(n, 6), torch.rand(n, generator=g))
    ths = torch.stack(ths, 1)
    return ths + sigma * torch.randn(n, K, generator=g), torch.stack(succ, 1), ths


def test_fit_pfa_and_checkpoint_rmse_heldout():
    true = torch.tensor([6.0, 0.3, 8.0, -0.4, 6.0, 0.9])
    obs, s, _ = synth(400, 20, true, 0.08, 1)
    p, sig = fit.fit_pfa(obs, s)
    assert abs(sig - 0.08) < 0.02
    grid = torch.linspace(0, 1, 11)
    a0, a1 = (rates(grid, q.expand(11, 6))[0] for q in (true, p))
    assert (a0 - a1).abs().mean() < 0.07
    obs, s, th = synth(300, 20, true, 0.08, 2)
    fitted = fit.checkpoint_rmse(p, sig, obs, s, th)
    oracle = fit.checkpoint_rmse(true, torch.tensor(0.08), obs, s, th)
    persist = ((obs[:, :-1] - th[:, 1:]) ** 2).mean(0).sqrt()
    assert fitted.shape == (19,)
    assert fitted.mean() < 1.05 * oracle.mean() and fitted.mean() < persist.mean()


def test_mode_redrawn_only_on_direction_change():
    n, th = 4000, torch.zeros(4000)
    p = LearnerParams(rev=NoiseParams(wrong_novice=0.5, tau_wrong=1e9), fwd=NoiseParams(wrong_novice=0.0,
                                                                                        tau_wrong=1e9))
    lrn = Learner(n, 0.1, p)
    e = torch.full((n,), 0.5)
    d = torch.ones(n)
    lrn.reset(th, direction=-d)
    first = lrn.wrong.clone()
    for _ in range(5):
        lrn.act(e, th, -d)
    lrn.act(e, th, 0 * d)  # neutral keeps reverse
    assert torch.equal(lrn.wrong, first) and (lrn.dir == -1).all()
    lrn.act(e, th, d)
    assert not lrn.wrong.any()
    lrn.act(e, th, -d)
    assert abs(lrn.wrong.float().mean() - 0.5) < 0.04
    assert abs((lrn.wrong == first).float().mean() - 0.5) < 0.04  # independent of the first reverse leg
    lrn.act(e, th, d)
    assert not lrn.wrong.any()


def test_directional_fit_from_rfrf_logs():
    torch.manual_seed(1)
    n, T, dt = 150, 320, 0.1
    direction = torch.where((torch.arange(T) // 80) % 2 == 0, -1, 1).expand(n, T)
    th = torch.rand(n)
    e = 0.5 * torch.sin(torch.arange(T) * 0.15 + 6.28 * torch.rand(n, 1))
    true = LearnerParams(rev=NoiseParams(sigma_novice=0.3, wrong_novice=0.4),
                         fwd=NoiseParams(sigma_novice=0.15, wrong_novice=0.02))
    lrn = Learner(n, dt, true, seed=3)
    lrn.reset(th, direction=direction[:, 0])
    a = torch.stack([lrn.act(e[:, t], th, direction[:, t]) for t in range(T)], 1)
    p = fit.fit_learner_directional(e, a, direction, th, dt, length=40, steps=200)
    assert abs(p.rev.sigma_novice - 0.3) < 0.06 and abs(p.fwd.sigma_novice - 0.15) < 0.05
    assert abs(p.rev.wrong_novice - 0.4) < 0.12 and p.fwd.wrong_novice < 0.12


def signals(n, **kw):
    f = torch.zeros(n, dtype=torch.bool)
    d = {"pos": torch.zeros(n, 2), "hitch": torch.zeros(n), "misaligned": f, "parked": f, "forward_clear": ~f,
         "fresh": f, "reverse_gear": ~f}
    return GearSignals(**{**d, **kw})


def test_gear_late_spurious_position_and_rfrf():
    n = 2000
    half = torch.cat([torch.zeros(n // 2), torch.ones(n // 2)])
    calm = GearParams(spurious_rate=0, position_prob=0)
    g = SkillGear(n, 0.1, calm)
    g.reset()
    start = torch.zeros(n)
    for i in range(40):
        m = g(half, signals(n, hitch=torch.full((n,), 1.0)))
        start = torch.where((start == 0) & (m > 0), torch.tensor(float(i + 1)), start)
    assert start[-1] == 1 and start[0] > 15  # novice reacts about 2 s late
    g = SkillGear(n, 0.1, GearParams(position_prob=0, spurious_rate=0.2))
    g.reset()
    went = torch.zeros(n, dtype=torch.bool)
    for _ in range(50):
        went |= g(half, signals(n)) > 0
    assert 0.4 < went[: n // 2].float().mean() < 0.85 and not went[n // 2:].any()
    g = SkillGear(n, 0.1, GearParams(spurious_rate=0, position_prob=1.0))
    g.reset()
    assert (g(half, signals(n, fresh=torch.ones(n, dtype=torch.bool))) == 1).all()
    assert (g(half, signals(n, pos=torch.full((n, 2), 9.0))) == -1).all()  # positioned, now reverse
    assert (g(half, signals(n, fresh=torch.zeros(n, dtype=torch.bool))) == -1).all()
    # repeated pull-ups
    g = SkillGear(4, 0.1, calm)
    g.reset()
    one, seq, pos = torch.ones(4), [], 0.0
    for hitch in (0.0, 1.0, 0.0, 1.0, 0.0):
        pos += 5
        seq.append(int(g(one, signals(4, hitch=torch.full((4,), hitch), pos=torch.full((4, 2), pos)))[0]))
    assert seq == [-1, 1, -1, 1, -1]
    assert (g(one, signals(4, parked=torch.ones(4, dtype=torch.bool))) == 0).all()
    blocked = signals(4, hitch=one, forward_clear=torch.zeros(4, dtype=torch.bool))
    assert (g(one, blocked) == -1).all()
