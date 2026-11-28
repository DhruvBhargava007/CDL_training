"""Hybrid PFA skill dynamics.

Paper: on success, up with prob aS(theta), down with bS(theta), else unchanged; on failure, up with aF(theta)
(no failure down-skill). Each rate is a sigmoid with slope and offset; aS and bS fall with theta, aF rises;
parameters are randomized per training episode. ASSUMPTIONS (ours): the step size, all ranges, and scaling
aS, bS down together if they sum above 1.
Only segment success and failure drive skill. Pull-ups are not events here and never count as failures.

model="paper" (default here, the behaviour above): the event is judged on whatever outcome the caller passes
(in CoachEnv, the executed = blended outcome), so assistance never costs learning. Under that model lam = 1 gives
the most successes and the most up-skill, and a coach has nothing to trade off.

model="guidance" (default for coach training and evaluation, see rl/coach/train.py and evaluate.py) adds two terms:
  1. Practice credit. Every transition probability of a segment is scaled by c = (1 - m ** p) ** kappa, where m is
     the mean lam over the segment, p ~ U[p_range] and kappa ~ U[kappa_range] per learner. Read: the segment is an
     effective practice trial with probability c, otherwise skill is unchanged. Grounding: the guidance hypothesis (Salmoni, Schmidt & Walter
     1984; Schmidt 1991): guidance that does the task for the learner raises practice performance but the learner
     comes to depend on it and learns less; physical-guidance studies in motor learning and haptic shared control
     report the same (e.g. Winstein et al. 1994; Marchal-Crespo & Reinkensmeyer 2009). A segment the expert drove
     alone (lam = 1) teaches nothing. The same literature finds light, occasional or faded guidance harmless or
     helpful (Winstein: 50 % guidance frequency did not hurt retention; faded/bandwidth guidance helps), and the
     detriment growing with guidance strength and frequency; p > 1 encodes that light assistance is nearly free.
     Default p in [2, 4], kappa = 1: c(0.25) ~ 0.94-1.0, c(0.5) ~ 0.75-0.94, c(0.75) ~ 0.44-0.68, c(1) = 0.
     (A first try with p = 1, kappa in [0.5, 1.5], i.e. c = (1 - m) ** kappa, made every constant lam cost more
     than it gave: the best constant lam was 0 even for novices, see rl/coach/RESULTS.md.)
  2. Failure down-skill bF(theta) = sigmoid(-k (theta - o)), falling with theta and only sizeable at low theta.
     Grounding: the challenge point framework (Guadagnoli & Lee 2004): a task far above the learner's level gives
     too much information to use, and repeated failure there does not build skill (here it can even entrench the
     wrong-way habit or lose the plan). Also scaled by c (an error the expert made is not the learner's).
  ASSUMPTIONS (ours): the form of c and the p, kappa ranges, mean lam (not a disagreement-weighted lam) as the
  measure of assistance, kappa_range, the bF form and ranges, and scaling aF, bF down together if they sum above 1.
  Together they give the trade-off the coach must learn: at low theta, unassisted segments mostly fail (no gain,
  some loss) so some assistance pays; at high theta, segments pass anyway and assistance only removes credit.
"""
import torch

# Ranges keep aS + bS <= 1 so the scaling in rates() stays inactive and the trends stay monotone.
# order of the 6 parameters: slope, offset for aS, bS, aF. Slopes are magnitudes.
NAMES = ("aS_slope", "aS_offset", "bS_slope", "bS_offset", "aF_slope", "aF_offset")
DEFAULT_RANGES = torch.tensor([[3.0, 6.0], [0.1, 0.4], [6.0, 10.0], [-0.6, -0.4], [3.0, 8.0], [0.6, 1.2]])
STEP = 0.1
MODELS = ("paper", "guidance")
KAPPA_RANGE = (1.0, 1.0)
P_RANGE = (2.0, 4.0)
# bF slope, offset. At theta = 0, bF is 0.04 .. 0.23; at theta = 0.3 it is below 0.05.
FAIL_DOWN_RANGES = torch.tensor([[6.0, 10.0], [-0.4, -0.2]])


def rates(theta, params):
    """theta (...,), params (..., 6) -> (aS, bS, aF), each in [0, 1] with aS + bS <= 1."""
    ks, os_, kb, ob, kf, of = params.unbind(-1)
    a = torch.sigmoid(-ks * (theta - os_))
    b = torch.sigmoid(-kb * (theta - ob))
    z = (a + b).clamp(min=1.0)
    return a / z, b / z, torch.sigmoid(kf * (theta - of))


def fail_down(theta, fparams):
    """theta (...,), fparams (..., 2) slope, offset -> bF in [0, 1], falling with theta."""
    k, o = fparams.unbind(-1)
    return torch.sigmoid(-k * (theta - o))


def credit(lam_mean, kappa, p=1.0):
    """Practice credit c = (1 - lam_mean ** p) ** kappa in [0, 1]."""
    return (1 - lam_mean.clamp(0, 1) ** p) ** kappa


def sample_params(n, gen=None, ranges=DEFAULT_RANGES, device="cpu"):
    r = ranges.to(device)
    return r[:, 0] + (r[:, 1] - r[:, 0]) * torch.rand(n, r.shape[0], generator=gen, device=device)


def probs(theta, success, failure, params, credit_=None, fparams=None):
    """(p_up, p_down) of one event. Failure takes precedence over success. No event -> (0, 0)."""
    a, b, f = rates(theta, params)
    bf = torch.zeros_like(f) if fparams is None else fail_down(theta, fparams)
    z = (f + bf).clamp(min=1.0)
    f, bf = f / z, bf / z
    c = torch.ones_like(a) if credit_ is None else credit_
    ok, fail = (success & ~failure).float(), failure.float()
    return c * (ok * a + fail * f), c * (ok * b + fail * bf)


def transition(theta, success, failure, params, u, step=STEP, credit_=None, fparams=None):
    """One event update. u: uniform (B,). Failure takes precedence over success. Theta stays in [0, 1].

    With credit_ None and fparams None this is exactly the paper model."""
    up_p, down_p = probs(theta, success, failure, params, credit_, fparams)
    up, down = u < up_p, (u >= up_p) & (u < up_p + down_p)
    return (theta + step * (up.float() - down.float())).clamp(0, 1)


def expected_delta(theta, success, failure, params, step=STEP, credit_=None, fparams=None):
    """E[theta' - theta] of transition() given the event (Rao-Blackwellized reward), clamping included."""
    up_p, down_p = probs(theta, success, failure, params, credit_, fparams)
    return up_p * (theta + step).clamp(max=1) - up_p * theta - down_p * (theta - (theta - step).clamp(min=0))


class SkillPFA:
    def __init__(self, num_envs, ranges=DEFAULT_RANGES, step=STEP, seed=0, device="cpu", model="paper",
                 kappa_range=KAPPA_RANGE, p_range=P_RANGE, fail_down_ranges=FAIL_DOWN_RANGES):
        if model not in MODELS:
            raise ValueError(f"model must be one of {MODELS}")
        self.n, self.ranges, self.stepsize, self.model = num_envs, ranges, step, model
        self.kappa_range, self.p_range, self.fail_down_ranges = kappa_range, p_range, fail_down_ranges
        self.device = torch.device(device)
        self.gen = torch.Generator(self.device).manual_seed(seed)
        self.theta = torch.zeros(num_envs, device=self.device)
        self.params = torch.zeros(num_envs, 6, device=self.device)
        self.kappa = torch.zeros(num_envs, device=self.device)
        self.p = torch.zeros(num_envs, device=self.device)
        self.fparams = torch.zeros(num_envs, 2, device=self.device)
        self.expected = torch.zeros(num_envs, device=self.device)  # E[delta theta] of the last update
        self.reset()

    @property
    def guidance(self):
        return self.model == "guidance"

    def reset(self, mask=None):
        """theta ~ U[0, 1] (paper, Alg. 1) and fresh sigmoid parameters for masked envs."""
        if mask is None:
            mask = torch.ones(self.n, dtype=torch.bool, device=self.device)
        th = torch.rand(self.n, generator=self.gen, device=self.device)
        pa = sample_params(self.n, self.gen, self.ranges, self.device)
        self.theta = torch.where(mask, th, self.theta)
        self.params = torch.where(mask[:, None], pa, self.params)
        if self.guidance:  # drawn only here so the paper model keeps its random stream
            lo, hi = self.kappa_range
            k = lo + (hi - lo) * torch.rand(self.n, generator=self.gen, device=self.device)
            fp = sample_params(self.n, self.gen, self.fail_down_ranges, self.device)
            lo, hi = self.p_range
            pw = lo + (hi - lo) * torch.rand(self.n, generator=self.gen, device=self.device)
            self.kappa, self.p = torch.where(mask, k, self.kappa), torch.where(mask, pw, self.p)
            self.fparams = torch.where(mask[:, None], fp, self.fparams)

    def credit(self, lam_mean):
        """Practice credit for a segment with this mean lam; 1 under the paper model or with lam_mean None."""
        if not self.guidance or lam_mean is None:
            return None
        return credit(lam_mean, self.kappa, self.p)

    def update(self, success, failure, lam_mean=None):
        """lam_mean: (B,) mean lam over the segment that just ended (ignored by the paper model)."""
        c = self.credit(lam_mean)
        fp = self.fparams if self.guidance else None
        self.expected = expected_delta(self.theta, success, failure, self.params, self.stepsize, c, fp)
        u = torch.rand(self.n, generator=self.gen, device=self.device)
        self.theta = transition(self.theta, success, failure, self.params, u, self.stepsize, c, fp)
        return self.theta
