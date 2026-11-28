"""Simulated practice sessions: skill gain over a fixed practice budget under each coaching scheme.

python -m rl.coach.evaluate --expert data/models/expert.pt --coach l2c=data/models/coach.pt --seeds 5

Each env is one simulated learner with theta0 ~ U[lo, hi] and its own PFA parameters, practicing for `budget_s`
of sim time with checkpoint resets (as in the study). Theta persists across attempts (unlike CoachEnv training
episodes). Same seed -> same learners, PFA draws and rigs for every scheme (common random numbers).
Schemes: none (lam 0), rbf (fade over the session; rbf_kw sets its schedule), mia (minimal correction, tol; it sees
the learner's command), wmia (state-only MIA on the road-wheel angle, baselines.wheel_mia_lambda), expert
(lam 1), and trained coaches that see the TRUE theta (deployment will use a belief instead: an optimistic upper
bound). A trained coach's lam is held for `hold` steps (its training decision interval); baselines act every step.
pfa_model: "guidance" (default; practice credit from the mean lam of each segment, see rl/learner/pfa.py) or
"paper" (the original model, where assistance never costs learning).
seg_lam_by_theta_bin: mean lam per finished segment, binned by theta at the segment's end. Bins no learner reached
are None (e.g. under lam = 1 and the guidance PFA nobody learns, so theta never leaves the start bins).
gear: "stopaware" (default; rl.learner.gear.StopAwareGear, HumanSpeed's coast-aware stop) or "skill" (the original
SkillGear, whose late stop leaves ~28 % of attempts standing past the box end until they time out).
These are simulated learners under our assumed learner and PFA models; gains say nothing about humans yet.
"""
import argparse
import json
import math

import torch

from rl.adapter import DockAdapter
from rl.coach.baselines import mia_lambda, rbf_lambda, wheel_mia_lambda
from rl.coach.env import to_lambda
from rl.learner.gear import GEARS, use_stop_aware
from rl.learner.model import Learner
from rl.learner.pfa import SkillPFA

STEER = 11  # index of "steer" (road-wheel angle / max_steer) in the dock obs, rl.export.EXPERT_KEYS


@torch.no_grad()
def session(expert_fn, scheme, n=2048, budget_s=2400.0, theta_range=(0.0, 0.5), seed=0, device="cpu",
            success_on="executed", proxy_tol=0.35, speed="skill", mia_tol=0.2, rules="recover",
            pfa_model="guidance", hold=1, rbf_kw=None, wmia_kw=None, gear="stopaware"):
    base = DockAdapter(n, device=device, seed=seed, rigs=True, reset_to="checkpoint", speed=speed, rules=rules)
    if gear == "stopaware":
        use_stop_aware(base, seed)
    elif gear != "skill":
        raise ValueError(f"gear must be one of {GEARS}")
    obs = base.reset()
    g = torch.Generator(device=base.device).manual_seed(seed + 99)
    pfa = SkillPFA(n, seed=seed + 1, device=base.device, model=pfa_model)
    lo, hi = theta_range
    pfa.theta = lo + (hi - lo) * torch.rand(n, generator=g, device=base.device)
    theta0 = pfa.theta.clone()
    learner = Learner(n, base.dt, None, seed + 2, base.device)
    direction = base.direction.clone()
    learner.reset(pfa.theta, None, direction)
    base.set_theta(pfa.theta)
    gap = torch.zeros(n, 2, device=base.device)
    steps = int(budget_s / base.dt)
    lam_sum = torch.zeros(n, 5, device=base.device)  # lam sum per theta bin (count in lam_cnt)
    lam_cnt = torch.zeros(n, 5, device=base.device)
    succ = torch.zeros(n, device=base.device)
    fails = torch.zeros(n, device=base.device)
    attempts = torch.zeros(n, device=base.device)
    rescues = torch.zeros(n, device=base.device)
    points = torch.zeros(n, device=base.device)  # CDL-style penalty points summed over finished attempts
    finished = torch.zeros(n, device=base.device)
    seg_lam = torch.zeros(n, 2, device=base.device)  # lam sum, count over the current segment
    seg_sum = torch.zeros(5, device=base.device)  # finished segments: sum of mean lam per theta bin
    seg_cnt = torch.zeros(5, device=base.device)
    credit_sum = torch.zeros((), device=base.device)
    lam = None
    for t in range(steps):
        expert = expert_fn(obs).clamp(-1, 1)
        human = learner.act(expert, pfa.theta, direction)
        if scheme == "none":
            lam = torch.zeros(n, device=base.device)
        elif scheme == "expert":
            lam = torch.ones(n, device=base.device)
        elif scheme == "rbf":
            lam = rbf_lambda(torch.full((n,), t / steps, device=base.device), **(rbf_kw or {}))
        elif scheme == "mia":
            lam = mia_lambda(human, expert, mia_tol)
        elif scheme == "wmia":
            lam = wheel_mia_lambda(obs[:, STEER], expert, pfa.theta, **(wmia_kw or {}))
        elif lam is None or t % hold == 0:
            o = torch.cat([obs, pfa.theta[:, None]], -1)
            if getattr(scheme, "wants_human", False):  # coach v3: also sees the learner's command (as MIA does)
                o = torch.cat([o, human[:, None]], -1)
            lam = to_lambda(scheme(o)[:, 0])
        b = (pfa.theta * 5).long().clamp(max=4)
        oh = torch.nn.functional.one_hot(b, 5).float()
        lam_sum, lam_cnt = lam_sum + oh * lam[:, None], lam_cnt + oh
        s = base.step((lam * expert + (1 - lam) * human)[:, None])
        gap = gap + torch.stack([(human - expert) ** 2, torch.ones_like(human)], -1)
        ok, bad = s.success, s.failure
        if success_on == "learner_proxy":
            good = (gap[:, 0] / gap[:, 1].clamp(min=1)).sqrt() <= proxy_tol
            ok, bad = s.success & good, s.failure | (s.success & ~good)
        seg_lam = seg_lam + torch.stack([lam, torch.ones_like(lam)], -1)
        lam_mean = seg_lam[:, 0] / seg_lam[:, 1].clamp(min=1)
        ev = ok | bad
        c = pfa.credit(lam_mean)
        credit_sum = credit_sum + (torch.where(ev, c, 0.0).sum() if c is not None else ev.float().sum())
        bin_end = (pfa.theta * 5).long().clamp(max=4)
        seg_sum.index_add_(0, bin_end, torch.where(ev, lam_mean, 0.0))
        seg_cnt.index_add_(0, bin_end, ev.float())
        pfa.update(ok, bad, lam_mean)
        base.set_theta(pfa.theta)
        succ, fails = succ + s.success.float(), fails + s.failure.float()
        done = s.terminated | s.truncated
        info = base.last_info
        attempts = attempts + info["success"].float()
        if "rescued" in info:
            rescues = rescues + info["rescued"].float()
            points = points + torch.where(done, info["score"], 0.0)
            finished = finished + done.float()
        direction = s.direction.clone()
        if done.any():
            learner.reset(pfa.theta, done, direction)
        clear = (done | s.success | s.failure)[:, None]
        gap, seg_lam = torch.where(clear, 0.0, gap), torch.where(clear, 0.0, seg_lam)
        obs = s.obs
    gain = pfa.theta - theta0
    return {"gain": gain.mean().item(), "gain_std": gain.std().item(), "theta_final": pfa.theta.mean().item(),
            "segments_passed": succ.mean().item(), "failures": fails.mean().item(),
            "completed_attempts": attempts.mean().item(), "rescues": rescues.mean().item(),
            "points_per_attempt": (points.sum() / finished.sum().clamp(min=1)).item(),
            "lam_by_theta_bin": _binned(lam_sum.sum(0), lam_cnt.sum(0)),
            "lam_low_theta": (lam_sum[:, :2].sum() / lam_cnt[:, :2].sum().clamp(min=1)).item(),
            "seg_lam_by_theta_bin": _binned(seg_sum, seg_cnt),
            "mean_credit": (credit_sum / seg_cnt.sum().clamp(min=1)).item()}


def _binned(total, count):
    """Per-bin means; None for a bin no learner visited (e.g. theta never reaches it), not a misleading 0."""
    return [(t / c).item() if c > 0 else None for t, c in zip(total, count)]


def coach_fn(ac, meta, expert_fn):
    """Trained coach as a scheme: [obs, theta] (B, D + 1) -> raw action, adding the expert feature if trained so.
    A coach trained with learner_obs takes [obs, theta, human] (B, D + 2) and has wants_human = True."""
    if meta.get("learner_obs"):
        def f(o):
            e = expert_fn(o[:, :-2]).clamp(-1, 1).reshape(-1, 1)
            h = o[:, -1:]
            return ac.act(torch.cat([o[:, :-1], e, h, h - e], -1))
        f.wants_human = True
        return f
    if not meta.get("expert_obs"):
        return ac.act
    return lambda o: ac.act(torch.cat([o, expert_fn(o[:, :-1]).clamp(-1, 1).reshape(-1, 1)], -1))


def ci95(xs):
    m = sum(xs) / len(xs)
    if len(xs) < 2:
        return m, float("nan")
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))
    t = {2: 12.71, 3: 4.30, 4: 3.18, 5: 2.78, 6: 2.57, 7: 2.45, 8: 2.36}.get(len(xs), 2.26)
    return m, t * sd / math.sqrt(len(xs))


def main(argv=None):
    from rl.export import load_expert_batched
    from rl.ppo import load_policy
    ap = argparse.ArgumentParser()
    ap.add_argument("--expert", required=True)
    ap.add_argument("--coach", action="append", default=[], help="name=path (repeatable)")
    ap.add_argument("--schemes", default="none,rbf,mia,expert")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed0", type=int, default=5000)
    ap.add_argument("--n", type=int, default=2048)
    ap.add_argument("--budget-s", type=float, default=2400.0)
    ap.add_argument("--success-on", default="executed")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--rules", choices=["recover", "terminate"], default="recover")
    ap.add_argument("--pfa-model", choices=["paper", "guidance"], default="guidance")
    ap.add_argument("--theta-range", type=float, nargs=2, default=(0.0, 0.5))
    ap.add_argument("--rbf", type=float, nargs=3, default=(0.8, 0.0, 1.0), metavar=("LAM0", "LAM1", "POWER"))
    ap.add_argument("--mia-tol", type=float, default=0.2)
    ap.add_argument("--wmia", type=float, nargs=4, default=(0.1, 0.0, 0.0, 0.0),
                    metavar=("TOL", "TOL_SLOPE", "FLOOR0", "FLOOR_SLOPE"))
    ap.add_argument("--hold", type=int, default=0, help="lam hold for trained coaches; 0 = from checkpoint meta")
    ap.add_argument("--gear", choices=GEARS, default="stopaware")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    ef = load_expert_batched(a.expert, a.device)
    schemes = {s: (s, 1) for s in a.schemes.split(",") if s}
    for c in a.coach:
        name, path = c.split("=")
        ac, meta = load_policy(path, a.device)
        schemes[name] = (coach_fn(ac, meta, ef), a.hold or int(meta.get("hold", 1)))
    res, gains = {}, {}
    rbf_kw = dict(zip(("lam0", "lam1", "power"), a.rbf))
    wmia_kw = dict(zip(("tol", "tol_slope", "floor0", "floor_slope"), a.wmia))
    for name, (sch, hold) in schemes.items():
        runs = [session(ef, sch, a.n, a.budget_s, theta_range=tuple(a.theta_range), seed=a.seed0 + k,
                        device=a.device, success_on=a.success_on, mia_tol=a.mia_tol, rules=a.rules,
                        pfa_model=a.pfa_model, hold=hold, rbf_kw=rbf_kw, wmia_kw=wmia_kw,
                        gear=a.gear)
                for k in range(a.seeds)]
        gains[name] = [r["gain"] for r in runs]
        agg = {k: ci95([r[k] for r in runs]) for k in ("gain", "theta_final", "segments_passed", "failures",
                                                        "completed_attempts", "lam_low_theta", "rescues",
                                                        "points_per_attempt", "mean_credit")}
        for key in ("lam_by_theta_bin", "seg_lam_by_theta_bin"):
            vals = [[r[key][i] for r in runs if r[key][i] is not None] for i in range(5)]
            agg[key] = [round(sum(v) / len(v), 3) if v else None for v in vals]
        # common random numbers: the per-seed difference to "none" has a much tighter CI than either gain
        if "none" in gains and name != "none":
            agg["gain_minus_none"] = ci95([x - y for x, y in zip(gains[name], gains["none"])])
        agg["gain_per_seed"] = gains[name]
        res[name] = agg
        print(name, json.dumps({k: [round(x, 4) for x in v] if isinstance(v, tuple) else v
                                for k, v in agg.items()}), flush=True)
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"args": vars(a), "results": res}, f, indent=1)
    return res


if __name__ == "__main__":
    main()
