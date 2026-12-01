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


# ---------------------------------------------------------------------------------------------------------------
# Coach v4: one recursive belief over theta for the whole attempt stream (grid HMM), numpy reference.
# rl/coach/features.py BatchedBelief is the batched torch twin used in training and inside coach_v4.ts; both read
# the same parameter dict (format below) and are tested to agree.
#
# Observation per passed segment k in {1, 2, 3} (C0-C1, C1-C2, C2-C3):
#   y_gap  = log(RMS(h - e) over the segment + 0.01)   learner command vs expert command (both normalized)
#   y_time = log(segment time in s)                     attempt time between the passes (rescues included)
#   m      = mean lam over the segment                   assistance received (known to the coach)
# Likelihood: y ~ N(a_k + b_k theta + c_k m, s_k) independently for gap and time. Transition after each pass:
# theta moves up / down by `step` with P = clamp(c0 + c1 theta) (fitted). Prior N(mu0, prior_sd) on the grid.
# ASSUMPTIONS: linear-Gaussian in theta and m, gap and time independent given theta, one shared belief (the paper
# keeps one per gate; sharing uses every segment for one skill), pass-only updates (rescues are not observed).
#
# Parameter dict: {"levels": 51, "prior_sd": 0.25, "step": 0.1, "up": [c0, c1], "down": [c0, c1],
#                  "segments": {"1": {"gap": [a, b, c, s], "time": [a, b, c, s]}, "2": ..., "3": ...},
#                  "source": "...", "n_rows": ...}
#
# REFIT FROM PILOT DATA (hook): build rows {segment, theta, lam, gap_rms, time_s} per passed segment from the pilot
# logs (rl.learner.fit replays give h and e per control step and the segment boundaries; theta must be a skill
# label, e.g. the rl.learner.fit.filter_skill posterior mean or a rank-normalized post-hoc score), call
# fit_filter(rows, kernel_pairs) and save_filter(...); rl.export then bakes the new file into a coach export
# (python -m rl.export --coach ... --belief <file>). Until then the parameters come from simulated learners
# (rl/coach/fit_belief_v4.py) and say nothing about humans.
# ---------------------------------------------------------------------------------------------------------------
import json as _json


def fit_filter(rows, kernel_pairs=None, step=0.1, levels=51, prior_sd=0.25, min_sigma=0.05, source=""):
    """rows: iterable of dicts {segment (1-3 or "C0-C1"...), theta, lam, gap_rms, time_s}. kernel_pairs: (theta
    at a pass, theta at the next pass of the same learner) pairs for the transition fit (None keeps a small default
    drift). Returns the parameter dict."""
    names = {"C0-C1": 1, "C1-C2": 2, "C2-C3": 3}
    by = {1: [], 2: [], 3: []}
    for r in rows:
        k = names.get(r["segment"], r["segment"])
        by[int(k)].append((float(r["theta"]), float(r["lam"]), math.log(float(r["gap_rms"]) + 0.01),
                           math.log(max(float(r["time_s"]), 0.1))))
    seg = {}
    for k, v in by.items():
        if len(v) < 10:
            raise ValueError(f"segment {k}: need >= 10 rows, got {len(v)}")
        a = np.array(v)
        x = np.stack([np.ones(len(a)), a[:, 0], a[:, 1]], 1)
        out = {}
        for name, col in (("gap", 2), ("time", 3)):
            c, *_ = np.linalg.lstsq(x, a[:, col], rcond=None)
            s = max(min_sigma, float(np.sqrt(((a[:, col] - x @ c) ** 2).sum() / max(1, len(a) - 3))))
            out[name] = [float(c[0]), float(c[1]), float(c[2]), s]
        seg[str(k)] = out
    up, down = [0.15, -0.1], [0.02, 0.0]
    if kernel_pairs is not None and len(kernel_pairs) >= 20:
        p = np.asarray(kernel_pairs, float)
        th, d = p[:, 0], p[:, 1] - p[:, 0]
        x = np.stack([np.ones(len(th)), th], 1)
        up = [float(c) for c in np.linalg.lstsq(x, (d > step / 2).astype(float), rcond=None)[0]]
        down = [float(c) for c in np.linalg.lstsq(x, (d < -step / 2).astype(float), rcond=None)[0]]
    return {"levels": levels, "prior_sd": prior_sd, "step": step, "up": up, "down": down, "segments": seg,
            "source": source, "n_rows": int(sum(len(v) for v in by.values()))}


def save_filter(params, path):
    with open(path, "w") as f:
        _json.dump(params, f, indent=1)


def load_filter(path):
    with open(path) as f:
        return _json.load(f)


class SkillFilter:
    """Numpy reference of rl.coach.features.BatchedBelief for one learner."""

    def __init__(self, params, mu0=0.3, prior_sd=None):
        self.p = params
        self.grid = np.linspace(0, 1, int(params["levels"]))
        g, k = self.grid.size, round(params["step"] * (self.grid.size - 1))
        up = np.clip(params["up"][0] + params["up"][1] * self.grid, 0, 1)
        down = np.clip(params["down"][0] + params["down"][1] * self.grid, 0, 1)
        s = np.maximum(up + down, 1.0)
        up, down = up / s, down / s
        K = np.zeros((g, g))
        for i in range(g):
            K[i, i] += 1 - up[i] - down[i]
            K[i, min(g - 1, i + k)] += up[i]
            K[i, max(0, i - k)] += down[i]
        self.K = K
        self.reset(mu0, prior_sd)

    def reset(self, mu0, prior_sd=None):
        sd = self.p["prior_sd"] if prior_sd is None else prior_sd
        lb = -0.5 * ((self.grid - mu0) / sd) ** 2
        self.b = np.exp(lb - lb.max())
        self.b /= self.b.sum()

    def update(self, segment, gap_rms, time_s, lam):
        """One passed segment. Returns the posterior mean (after the skill transition)."""
        if not (np.isfinite(gap_rms) and np.isfinite(time_s) and time_s > 0 and gap_rms >= 0):
            raise ValueError("bad observation")
        c = self.p["segments"][str(int(segment))]
        ll = np.zeros_like(self.grid)
        for name, y in (("gap", math.log(gap_rms + 0.01)), ("time", math.log(max(time_s, 0.1)))):
            a, b, cl, s = c[name]
            ll += -0.5 * ((y - (a + b * self.grid + cl * lam)) / s) ** 2
        with np.errstate(divide="ignore"):
            lp = np.log(self.b) + ll
        p = np.exp(lp - lp.max())
        self.b = (p / p.sum()) @ self.K
        return self.mean()

    def mean(self):
        return float(self.b @ self.grid)

    def std(self):
        return float(np.sqrt(max(0.0, self.b @ (self.grid - self.mean()) ** 2)))
