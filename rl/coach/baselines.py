"""Non-learned coaches. ASSUMPTION: simplified forms. The paper's RBF uses a fixed curve plus a modulation rule
from its ref. [14], and its MIA is an RL copilot following ref. [8]; neither formula is in 2606.25337."""
import torch


def rbf_lambda(progress, lam0=0.8, lam1=0.0, power=1.0):
    """Fade lam0 -> lam1 with session progress in [0, 1]. Ignores skill and physical state."""
    return lam1 + (lam0 - lam1) * (1 - torch.as_tensor(progress).clamp(0, 1)) ** power


def mia_lambda(learner, expert, tol=0.2, active=None):
    """Smallest lam with |executed - expert| <= tol. Where active is False (no human input), lam = 1."""
    gap = (expert - learner).abs()
    lam = torch.where(gap > tol, 1 - tol / gap.clamp(min=1e-9), torch.zeros_like(gap))
    return lam if active is None else torch.where(active, lam, torch.ones_like(lam))


def mia_filter_lambda(learner, expert, is_safe, n=11):
    """Smallest grid lam whose executed steering passes is_safe(steer (B,)) -> (B,) bool; 1 if none does."""
    lam = torch.ones_like(expert)
    found = torch.zeros_like(expert, dtype=torch.bool)
    for c in torch.linspace(0, 1, n).tolist():
        hit = ~found & is_safe(c * expert + (1 - c) * learner)
        lam = torch.where(hit, torch.full_like(lam, c), lam)
        found |= hit
    return lam


def wheel_mia_lambda(steer, expert, theta, tol=0.1, tol_slope=0.0, floor0=0.0, floor_slope=0.0):
    """State-only MIA: like mia_lambda, but on the current road-wheel angle (obs "steer", which trails the executed
    command at the steering rate) instead of the learner's command, so it needs no learner input and fits the coach
    observation contract. tol = tol + tol_slope * theta; lam is at least clip(floor0 - floor_slope * theta).
    ASSUMPTION: ours, used as a state-only baseline and as the behaviour-cloning warm start of the coach."""
    lam = mia_lambda(steer, expert, tol + tol_slope * theta)
    return torch.maximum(lam, (floor0 - floor_slope * theta).clamp(0, 1))
