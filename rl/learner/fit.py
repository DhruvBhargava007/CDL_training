"""Fit learner and PFA to pilot data, and report checkpoint-level skill RMSE. Our procedure, not the paper's."""
import math

import torch

from rl.learner.model import LearnerParams, NoiseParams
from rl.learner.pfa import DEFAULT_RANGES, rates


def _logphi(x, mu, s):
    return -0.5 * ((x - mu) / s) ** 2 - s.log() - 0.5 * math.log(2 * math.pi)


def _emission(a, mu, s):
    """Censored Gaussian: clamped samples contribute tail mass."""
    cdf = torch.special.log_ndtr
    out = _logphi(a, mu, s)
    out = torch.where(a >= 1 - 1e-6, cdf((mu - 1) / s), out)
    return torch.where(a <= -1 + 1e-6, cdf((-1 - mu) / s), out)


def learner_nll(raw, expert, learner, theta, dt):
    """Mean NLL, sequences (N, T), theta (N,) constant per sequence. All samples must be one direction of travel.

    Two-mode (right/wrong-way) switching AR(1). The previous residual of a clamped sample is approximated by
    the clamped value, so heavy saturation biases tau_noise.
    """
    p = unpack(raw)
    rho, keep = torch.exp(-dt / p.tau_noise), torch.exp(-dt / p.tau_wrong)
    s = p.sigma(theta)
    pw = p.p_wrong(theta).clamp(1e-6, 1 - 1e-6)
    prior = torch.stack([1 - pw, pw], -1)  # (N, 2)
    tr = (keep * torch.eye(2) + (1 - keep) * prior[:, None, :]).log()  # (N, 2 from, 2 to)
    sign = torch.tensor([1.0, -1.0])
    mean = expert[..., None] * sign  # (N, T, 2)
    res = learner[..., None] - mean
    la = prior.log() + _emission(learner[:, 0, None], mean[:, 0], s[:, None])
    sc = s[:, None, None] * (1 - rho**2).sqrt()
    for t in range(1, learner.shape[1]):
        mu = mean[:, t, None, :] + rho * res[:, t - 1, :, None]  # (N, from, to)
        la = torch.logsumexp(la[:, :, None] + tr + _emission(learner[:, t, None, None], mu, sc), 1)
    return -torch.logsumexp(la, -1).mean() / learner.shape[1]


def unpack(raw):
    sp = torch.nn.functional.softplus
    return NoiseParams(sigma_novice=sp(raw[0]) + sp(raw[1]), sigma_expert=sp(raw[1]) + 1e-3,
                         tau_noise=sp(raw[2]) + 1e-2, wrong_novice=torch.sigmoid(raw[3]),
                         wrong_power=sp(raw[4]) + 0.1, tau_wrong=sp(raw[5]) + 1e-2)


def fit_learner(expert, learner, theta, dt, steps=250, lr=0.05):
    raw = torch.tensor([-0.5, -3.0, -0.5, -1.5, 1.0, 0.5], requires_grad=True)
    opt = torch.optim.Adam([raw], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        loss = learner_nll(raw, expert, learner, theta, dt)
        loss.backward()
        opt.step()
    with torch.no_grad():
        p = unpack(raw)
    return NoiseParams(**{k: float(v) for k, v in vars(p).items()}), float(loss.detach())


def direction_windows(expert, learner, direction, theta, length, sign):
    """Cut (N, T) logs into windows of `length` steps spent entirely in one direction (sign -1 or +1).
    Runs restart at every direction change, so the mode re-draw never falls inside a window."""
    es, ls, ths = [], [], []
    for i in range(direction.shape[0]):
        ok = (direction[i] == sign).tolist()
        t = 0
        while t + length <= len(ok):
            if all(ok[t:t + length]):
                es.append(expert[i, t:t + length])
                ls.append(learner[i, t:t + length])
                ths.append(theta[i])
                t += length
            else:
                t += 1
    if not es:
        raise ValueError(f"no windows of {length} steps with direction {sign}")
    return torch.stack(es), torch.stack(ls), torch.stack(ths)


def fit_learner_directional(expert, learner, direction, theta, dt, length=40, **kw):
    """Separate forward and reverse fits from mixed R/F logs."""
    fits = {k: fit_learner(*direction_windows(expert, learner, direction, theta, length, s), dt, **kw)[0]
            for k, s in (("rev", -1), ("fwd", 1))}
    return LearnerParams(**fits)


def _grid_transitions(grid, params):
    """(2, G, G): [failure, success] matrices for a uniform grid."""
    a, b, f = rates(grid, params.expand(len(grid), 6))
    g = len(grid)
    up, down = torch.arange(g).add(1).clamp(max=g - 1), torch.arange(g).sub(1).clamp(min=0)
    eye = torch.eye(g)
    s = eye[up] * a[:, None] + eye[down] * b[:, None] + eye * (1 - a - b)[:, None]
    return torch.stack([eye[up] * f[:, None] + eye * (1 - f)[:, None], s])


def filter_skill(params, sigma, obs, success, levels=11):
    """HMM filter. obs (N, K): noisy per-checkpoint skill readings. success (N, K) bool: outcome of segment k,
    which drives the transition from reading k to k + 1.
    Returns (mean log-likelihood, one-step-ahead predictions (N, K))."""
    grid = torch.linspace(0, 1, levels)
    tr = _grid_transitions(grid, params)
    b = torch.full((obs.shape[0], levels), 1.0 / levels)
    ll, preds = torch.zeros(()), []
    for k in range(obs.shape[1]):
        preds.append(b @ grid)
        joint = (b + 1e-30).log() + _logphi(obs[:, k, None], grid, sigma)
        z = torch.logsumexp(joint, 1)
        ll = ll + z.mean()
        b = torch.einsum("ng,ngh->nh", (joint - z[:, None]).exp(), tr[success[:, k].long()])
    return ll / obs.shape[1], torch.stack(preds, 1)


def fit_pfa(obs, success, steps=250, lr=0.05, levels=11):
    """Max marginal likelihood for shared PFA params and reading noise. Returns (params (6,), sigma)."""
    mid = DEFAULT_RANGES.mean(1)
    pos = torch.tensor([True, False, True, False, True, False])
    raw = torch.where(pos, mid.log(), mid).clone().requires_grad_(True)
    ls = torch.tensor(-2.0, requires_grad=True)
    opt = torch.optim.Adam([raw, ls], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        ll, _ = filter_skill(torch.where(pos, raw.exp(), raw), ls.exp(), obs, success, levels)
        # weak prior: bS and aF are poorly identified from short sequences
        loss = -ll + 1e-3 * ((raw - torch.where(pos, mid.log(), mid)) ** 2).sum()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return torch.where(pos, raw.exp(), raw).clone(), ls.exp().clone()


def checkpoint_rmse(params, sigma, obs, success, target=None, levels=11):
    """One-step-ahead RMSE per checkpoint 1..K-1, shape (K-1,), against target (default: the readings).
    Use held-out sequences."""
    with torch.no_grad():
        _, pred = filter_skill(params, sigma, obs, success, levels)
    err = pred - (obs if target is None else target)
    return (err[:, 1:] ** 2).mean(0).sqrt()
