"""Recursive grid belief over skill theta, one independent belief per checkpoint segment.

Paper: b+(theta) ~ P(o|theta) b(theta); Gaussian on segment passage time, centred on a skill-dependent target
time from pilot data, independent belief per gate. That is the default here (Likelihood).
ASSUMPTIONS: linear target time, constant sigma, uniform prior, optional diffusion between attempts (default
off), equal-weight mean over informative segments for a scalar.

Optional (ours, not the paper's): JointLikelihood. Passage time is confounded by re-backing, since a pull-up adds
time whatever the skill. It models P(pullups | theta) P(time | theta, pullups): Poisson count, then a Gaussian
time with an additive cost per pull-up. `time` may be passage time or active time (time with the truck moving);
use the same one for fitting and updating. The sign of the count effect is not constrained, since a skilled
driver may choose to pull up more. Pull-ups are evidence, never a failure.

Fallback: if fitted time does not fall with skill in a segment (and, for the joint model, counts do not help
either), the time slope is set to 0, so time does not move that belief, and a warning is issued. A segment with no
skill information at all has informative = False and is left out of the scalar mean. Use on_flat="raise" to stop.
"""
import math
import warnings
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Likelihood:
    t0: float  # target time at theta = 0, s
    t1: float  # target time at theta = 1, s
    sigma: float

    @property
    def informative(self):
        return self.t0 != self.t1

    def log(self, t, theta, pullups=None):
        """pullups is accepted and ignored, so both likelihoods share one interface."""
        mu = self.t0 + (self.t1 - self.t0) * theta
        return -0.5 * ((t - mu) / self.sigma) ** 2 - np.log(self.sigma)


@dataclass(frozen=True)
class JointLikelihood:
    t0: float
    t1: float
    sigma: float
    per_pullup: float  # s added by each pull-up
    log_rate0: float  # log expected pull-up count at theta = 0
    log_rate1: float  # at theta = 1

    @property
    def informative(self):
        return self.t0 != self.t1 or self.log_rate0 != self.log_rate1

    def log(self, t, theta, pullups=None):
        if pullups is None or pullups < 0 or pullups != int(pullups):
            raise ValueError("this segment needs a pull-up count >= 0")
        lr = self.log_rate0 + (self.log_rate1 - self.log_rate0) * theta
        mu = self.t0 + (self.t1 - self.t0) * theta + self.per_pullup * pullups
        return (pullups * lr - np.exp(lr) - math.lgamma(pullups + 1)
                - 0.5 * ((t - mu) / self.sigma) ** 2 - np.log(self.sigma))


def _groups(segment, theta, *cols):
    segment, theta = np.asarray(segment), np.asarray(theta, float)
    for s in np.unique(segment):
        m = segment == s
        if m.sum() < 5 or np.ptp(theta[m]) < 1e-6:
            raise ValueError(f"segment {s}: need >= 5 samples with varying theta")
        yield s.item(), theta[m], *(np.asarray(c, float)[m] for c in cols)


def _flat(seg, on_flat):
    msg = f"segment {seg}: time does not fall with skill; time slope set to 0"
    if on_flat == "raise":
        raise ValueError(msg)
    warnings.warn(msg, stacklevel=3)


def _ols(a, y, min_sigma):
    c, *_ = np.linalg.lstsq(a, y, rcond=None)
    dof = max(1, len(y) - a.shape[1])
    return c, max(min_sigma, float(np.sqrt(((y - a @ c) ** 2).sum() / dof)))


def fit_likelihoods(segment, theta, time, min_sigma=0.1, on_flat="warn"):
    """Paper-style time likelihood per segment, least squares from labelled pilot data."""
    out = {}
    for s, th, t in _groups(segment, theta, time):
        one = np.ones_like(th)
        (c, k), sig = _ols(np.stack([one, th], 1), t, min_sigma)
        if k >= 0:
            _flat(s, on_flat)
            (c,), sig = _ols(one[:, None], t, min_sigma)
            k = 0.0
        out[s] = Likelihood(float(c), float(c + k), sig)
    return out


def _poisson(th, n, iters=50, ridge=1e-3):
    a = np.stack([np.ones_like(th), th], 1)
    w = np.array([math.log(n.mean() + 0.05), 0.0])
    for _ in range(iters):
        mu = np.exp(np.clip(a @ w, -10, 5))
        g = a.T @ (n - mu) - ridge * w
        w = w + np.clip(np.linalg.solve((a * mu[:, None]).T @ a + (ridge + 1e-6) * np.eye(2), g), -1, 1)
    return w


def fit_joint_likelihoods(segment, theta, time, pullups, min_sigma=0.1, on_flat="warn"):
    out = {}
    for s, th, t, n in _groups(segment, theta, time, pullups):
        one = np.ones_like(th)
        cols = [one, th, n] if np.ptp(n) > 0 else [one, th]
        c, sig = _ols(np.stack(cols, 1), t, min_sigma)
        k = c[1]
        if k >= 0:
            _flat(s, on_flat)
            c, sig = _ols(np.stack([cols[0], *cols[2:]], 1), t, min_sigma)
            k, c = 0.0, np.insert(c, 1, 0.0)
        per = float(c[2]) if len(c) > 2 else 0.0
        a, b = _poisson(th, n) if np.ptp(n) > 0 else (math.log(n.mean() + 0.05), 0.0)
        out[s] = JointLikelihood(float(c[0]), float(c[0] + k), sig, per, float(a), float(a + b))
    return out


class SkillBelief:
    def __init__(self, likelihoods, levels=101, prior=None, diffusion=0.0):
        self.lik, self.grid = dict(likelihoods), np.linspace(0, 1, levels)
        p = np.ones(levels) if prior is None else np.asarray(prior, float)
        if p.shape != (levels,) or (p < 0).any() or not np.isfinite(p).all() or p.sum() <= 0:
            raise ValueError("bad prior")
        self.b = {s: p / p.sum() for s in self.lik}
        self.kernel = None
        if diffusion > 0:
            k = np.exp(-0.5 * ((self.grid[:, None] - self.grid) / diffusion) ** 2)
            self.kernel = k / k.sum(1, keepdims=True)

    def update(self, segment, time, pullups=None):
        """Bayes update from a passed segment. Bad input raises and changes nothing."""
        if not np.isfinite(time) or time <= 0:
            raise ValueError("passage time must be finite and positive")
        loglik = self.lik[segment].log(time, self.grid, pullups)
        b = self.b[segment]
        if self.kernel is not None:
            b = b @ self.kernel
        with np.errstate(divide="ignore"):
            logp = np.log(b) + loglik
        p = np.exp(logp - logp.max())
        self.b[segment] = p / p.sum()
        return self.mean(segment)

    def mean(self, segment=None):
        if segment is None:
            use = [s for s in self.b if self.lik[s].informative] or list(self.b)
            return float(np.mean([self.mean(s) for s in use]))
        return float(self.b[segment] @ self.grid)

    def std(self, segment):
        return float(np.sqrt(max(0.0, self.b[segment] @ (self.grid - self.mean(segment)) ** 2)))
