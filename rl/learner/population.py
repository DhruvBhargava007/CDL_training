"""A POPULATION of simulated learners for coach v4 training and benchmarking (rl/coach/benchmark.py).

Every learner (one env row) has its own parameters, drawn per family from uniform ranges:
  steering   reverse/forward noise (rl.learner.model's form, per-row scales), wrong-way rate, power and persistence,
             a steering gain error g0 at theta = 0 (over/under-steer, fading to 1 at theta = 1), a constant bias b0
             (fading likewise) and a reaction lag (the learner follows the expert command of `lag` steps ago).
  skill      hybrid PFA (rl.learner.pfa) with per-row sigmoid parameters, step size, practice-credit exponent p and
             kappa (the guidance PFA), failure down-skill, or the original paper PFA (assistance is free).
  dependence guidance dependence (the guidance hypothesis' performance side: learners who are helped a lot come to
             rely on the help and perform worse once it is withdrawn). State D in [0, 1]; after every segment event
             D <- D + eta (m - D), m = mean lam of the segment. The learner's PERFORMANCE skill is
             theta_perf = clamp(theta - delta * D); its retained skill theta is unchanged by D. theta_perf drives the
             steering noise and the gear model, theta drives the PFA rates. D decays during unassisted segments, so a
             post-test right after heavy help starts worse than theta says (the "withdrawal" effect).
ASSUMPTIONS (ours): every range, the gain/bias/lag forms, the D dynamics and its linear effect on performance. The
learner families are designed to span plausible behaviour, not fitted to humans. Held-out families are never used
in training (rl/coach/train_v4.py samples FAMILIES["train"] only).

Grounding for dependence: Salmoni, Schmidt & Walter (1984), Schmidt (1991): guidance raises performance during
practice but degrades it when guidance is removed; slacking under robotic assistance (Reinkensmeyer et al. 2009).
"""
import torch

from rl.learner.pfa import DEFAULT_RANGES, FAIL_DOWN_RANGES, fail_down, rates

# base NoiseParams values of rl.learner.model (reverse, forward)
REV = {"sigma_novice": 0.6, "sigma_expert": 0.03, "tau_noise": 0.5, "wrong_novice": 0.4, "wrong_power": 2.0, "tau_wrong": 1.5}
FWD = {"sigma_novice": 0.25, "sigma_expert": 0.02, "tau_noise": 0.5, "wrong_novice": 0.03, "wrong_power": 2.0, "tau_wrong": 1.5}
MAX_LAG = 8  # steps

# each entry: (lo, hi) uniform; "choice" lists are sampled uniformly
TRAIN = {
    "theta0": (0.0, 0.8),
    "sig_scale": (0.6, 1.4),  # multiplies sigma_novice in both directions
    "wrong_novice": (0.15, 0.6),  # reverse; forward stays REV-independent (FWD)
    "wrong_power": (1.0, 3.0),
    "tau_wrong": (0.75, 3.0),
    "tau_noise": (0.25, 1.0),
    "gain0": (0.75, 1.3),
    "bias0": (0.0, 0.0),  # magnitude; the sign is random
    "lag": (0, 0),  # steps, integer
    "step": (0.07, 0.13),
    "p": (2.0, 4.0),
    "kappa": (0.8, 1.25),
    "guidance": 1.0,  # probability of the guidance PFA (else the paper PFA)
    "delta": (0.0, 0.3),
    "eta": (0.1, 0.4),
    "aS_offset": tuple(DEFAULT_RANGES[1].tolist()),
}


def _fam(**kw):
    return {**TRAIN, "theta0": (0.0, 0.6), **kw}


FAMILIES = {
    "train": TRAIN,
    "indist": _fam(),  # the training ranges, novice-to-intermediate start (the study population)
    "lag": _fam(lag=(3, 6)),  # held out: reacts 0.3-0.6 s late (no lag in training)
    "bias": _fam(bias0=(0.1, 0.25)),  # held out: constant steering offset (none in training)
    "sensitive": _fam(p=(1.2, 2.0), delta=(0.3, 0.5)),  # held out: strong guidance dependence
    "fastslow": _fam(step=((0.04, 0.07), (0.13, 0.2)), aS_offset=(0.0, 0.6)),  # held out: learning rates
    "paper": _fam(guidance=0.0, delta=(0.0, 0.0)),  # held out: assistance never costs learning
    "skilled": _fam(theta0=(0.6, 1.0)),  # held out start: already skilled
}
HELD_OUT = ("lag", "bias", "sensitive", "fastslow", "paper", "skilled")


def _u(n, rng, gen, device):
    """rng: (lo, hi) or a tuple of (lo, hi) intervals (pick one uniformly)."""
    if isinstance(rng[0], (tuple, list)):
        k = torch.randint(len(rng), (n,), generator=gen, device=device)
        lo = torch.tensor([r[0] for r in rng], device=device)[k]
        hi = torch.tensor([r[1] for r in rng], device=device)[k]
    else:
        lo, hi = (torch.full((n,), float(v), device=device) for v in rng)
    return lo + (hi - lo) * torch.rand(n, generator=gen, device=device)


def sample(family, n, gen, device="cpu"):
    """Dict of (n,) tensors for one family (name or dict of ranges)."""
    f = FAMILIES[family] if isinstance(family, str) else family
    d = {k: _u(n, f[k], gen, device) for k in ("theta0", "sig_scale", "wrong_novice", "wrong_power", "tau_wrong",
                                                "tau_noise", "gain0", "step", "p", "kappa", "delta", "eta")}
    sign = torch.where(torch.rand(n, generator=gen, device=device) < 0.5, -1.0, 1.0)
    d["bias0"] = sign * _u(n, f["bias0"], gen, device)
    lo, hi = f["lag"]
    d["lag"] = torch.randint(int(lo), int(hi) + 1, (n,), generator=gen, device=device)
    d["guidance"] = torch.rand(n, generator=gen, device=device) < f["guidance"]
    pa = DEFAULT_RANGES.to(device)
    pfa = pa[:, 0] + (pa[:, 1] - pa[:, 0]) * torch.rand(n, 6, generator=gen, device=device)
    pfa[:, 1] = _u(n, f["aS_offset"], gen, device)
    d["pfa"] = pfa
    fr = FAIL_DOWN_RANGES.to(device)
    d["fparams"] = fr[:, 0] + (fr[:, 1] - fr[:, 0]) * torch.rand(n, 2, generator=gen, device=device)
    return d


def _where(mask, new, old):
    m = mask.view(-1, *([1] * (old.dim() - 1)))
    return torch.where(m, new.to(old.dtype), old)


class Population:
    """Learner steering + skill + dependence for B rows. All per-row parameters live in self.p (dict of tensors)."""

    def __init__(self, num_envs, dt, family="train", seed=0, device="cpu"):
        self.n, self.dt, self.device = num_envs, dt, torch.device(device)
        self.family = family
        self.gen = torch.Generator(self.device).manual_seed(seed)
        self.p = sample(family, num_envs, self.gen, self.device)
        z = torch.zeros(num_envs, device=self.device)
        self.theta, self.D, self.expected = self.p["theta0"].clone(), z.clone(), z.clone()
        self.noise, self.wrong = z.clone(), z.bool()
        self.dir = torch.full((num_envs,), -1, device=self.device, dtype=torch.long)
        self.buf = torch.zeros(num_envs, MAX_LAG + 1, device=self.device)  # expert command history, newest at 0

    # ---- parameters
    def resample(self, mask, family=None, theta0=None):
        """New learners in masked rows (fresh parameters, theta0, D = 0)."""
        new = sample(family or self.family, self.n, self.gen, self.device)
        self.p = {k: _where(mask, new[k], v) for k, v in self.p.items()}
        th = self.p["theta0"] if theta0 is None else theta0
        self.theta = torch.where(mask, th, self.theta)
        self.D = torch.where(mask, 0.0, self.D)
        self.buf = torch.where(mask[:, None], 0.0, self.buf)

    @property
    def theta_perf(self):
        return (self.theta - self.p["delta"] * self.D).clamp(0, 1)

    def _dirpar(self, theta):
        """Per-row (sigma, p_wrong, rho_noise, keep_wrong) for the current direction."""
        p, fwd = self.p, self.dir > 0
        nov = (1 - theta).clamp(0, 1)
        s_rev = REV["sigma_expert"] + (REV["sigma_novice"] * p["sig_scale"] - REV["sigma_expert"]) * nov
        s_fwd = FWD["sigma_expert"] + (FWD["sigma_novice"] * p["sig_scale"] - FWD["sigma_expert"]) * nov
        w_rev = p["wrong_novice"] * nov ** p["wrong_power"]
        w_fwd = FWD["wrong_novice"] * nov ** FWD["wrong_power"]
        rho = torch.exp(-self.dt / torch.where(fwd, FWD["tau_noise"], p["tau_noise"]))
        keep = torch.exp(-self.dt / torch.where(fwd, FWD["tau_wrong"], p["tau_wrong"]))
        return torch.where(fwd, s_fwd, s_rev), torch.where(fwd, w_fwd, w_rev), rho, keep

    def _rand(self):
        return torch.rand(self.n, generator=self.gen, device=self.device)

    def reset_attempt(self, mask, direction=None):
        """Fresh noise / mode at an attempt start (masked rows)."""
        if direction is not None:
            d = direction.sign().long()
            self.dir = torch.where(mask & (d != 0), d, self.dir)
        _, pw, _, _ = self._dirpar(self.theta_perf)
        self.noise = torch.where(mask, torch.randn(self.n, generator=self.gen, device=self.device), self.noise)
        self.wrong = torch.where(mask, self._rand() < pw, self.wrong)
        self.buf = torch.where(mask[:, None], 0.0, self.buf)

    def act(self, expert, direction=None):
        """Learner steering (B,) for the expert command (B,). Uses theta_perf."""
        changed = torch.zeros_like(self.wrong)
        if direction is not None:
            d = direction.sign().long()
            changed = (d != 0) & (d != self.dir)
            self.dir = torch.where(d != 0, d, self.dir)
        th = self.theta_perf
        sigma, pw, rho, keep = self._dirpar(th)
        self.noise = rho * self.noise + (1 - rho ** 2).sqrt() * torch.randn(self.n, generator=self.gen,
                                                                             device=self.device)
        redraw = changed | (self._rand() > keep)
        self.wrong = torch.where(redraw, self._rand() < pw, self.wrong)
        self.buf = torch.cat([expert[:, None], self.buf[:, :-1]], 1)
        e = self.buf.gather(1, self.p["lag"].clamp(0, MAX_LAG)[:, None])[:, 0]
        nov = (1 - th).clamp(0, 1)
        gain = 1 + (self.p["gain0"] - 1) * nov
        mean = torch.where(self.wrong, -e, e) * gain + self.p["bias0"] * nov
        return (mean + sigma * self.noise).clamp(-1, 1)

    # ---- skill
    def probs(self, success, failure, lam_mean):
        """(p_up, p_down) of one segment event, per row's PFA (guidance or paper)."""
        th, p = self.theta, self.p
        a, b, f = rates(th, p["pfa"])
        g = p["guidance"]
        bf = torch.where(g, fail_down(th, p["fparams"]), torch.zeros_like(f))
        z = (f + bf).clamp(min=1.0)
        f, bf = f / z, bf / z
        c = torch.where(g, (1 - lam_mean.clamp(0, 1) ** p["p"]) ** p["kappa"], torch.ones_like(th))
        ok, bad = (success & ~failure).float(), failure.float()
        return c * (ok * a + bad * f), c * (ok * b + bad * bf)

    def update(self, success, failure, lam_mean, learn=True):
        """Segment events (B,) bool. Returns the expected delta theta (Rao-Blackwellized). learn=False (tests):
        theta is frozen, D still moves."""
        ev = success | failure
        step = self.p["step"]
        up, down = self.probs(success, failure, lam_mean)
        th = self.theta
        self.expected = up * ((th + step).clamp(max=1) - th) - down * (th - (th - step).clamp(min=0))
        if learn:
            u = self._rand()
            d = (u < up).float() - ((u >= up) & (u < up + down)).float()
            self.theta = (th + step * d).clamp(0, 1)
        else:
            self.expected = torch.zeros_like(self.expected)
        self.D = torch.where(ev, self.D + self.p["eta"] * (lam_mean.clamp(0, 1) - self.D), self.D)
        return self.expected

    def retained(self):
        """Skill that a post-test right now would show at its start (theta - delta * D)."""
        return self.theta_perf


def describe(family):
    f = FAMILIES[family]
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in f.items()}

