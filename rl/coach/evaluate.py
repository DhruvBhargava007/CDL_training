"""Simulated practice sessions: skill gain over a fixed practice budget under each coaching scheme.

python -m rl.coach.evaluate --expert data/models/expert.pt --coach l2c=data/models/coach.pt --seeds 5

Each env is one simulated learner with theta0 ~ U[lo, hi] and its own PFA parameters, practicing for `budget_s`
of sim time with checkpoint resets (as in the study). Theta persists across attempts (unlike CoachEnv training
episodes). Same seed -> same learners, PFA draws and rigs for every scheme (common random numbers).
Schemes: none (lam 0), rbf (fade over the session), mia (minimal correction, tol), expert (lam 1), and trained
coaches that see the TRUE theta (deployment will use a belief instead: an optimistic upper bound).
These are simulated learners under our assumed learner and PFA models; gains say nothing about humans yet.
"""
import argparse
import json
import math

import torch

from rl.adapter import DockAdapter
from rl.coach.baselines import mia_lambda, rbf_lambda
from rl.coach.env import to_lambda
from rl.learner.model import Learner
from rl.learner.pfa import SkillPFA


@torch.no_grad()
def session(expert_fn, scheme, n=2048, budget_s=2400.0, theta_range=(0.0, 0.5), seed=0, device="cpu",
            success_on="executed", proxy_tol=0.35, speed="skill", mia_tol=0.2, rules="recover"):
    base = DockAdapter(n, device=device, seed=seed, rigs=True, reset_to="checkpoint", speed=speed, rules=rules)
    obs = base.reset()
    g = torch.Generator(device=base.device).manual_seed(seed + 99)
    pfa = SkillPFA(n, seed=seed + 1, device=base.device)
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
    for t in range(steps):
        expert = expert_fn(obs).clamp(-1, 1)
        human = learner.act(expert, pfa.theta, direction)
        if scheme == "none":
            lam = torch.zeros(n, device=base.device)
        elif scheme == "expert":
            lam = torch.ones(n, device=base.device)
        elif scheme == "rbf":
            lam = rbf_lambda(torch.full((n,), t / steps, device=base.device))
        elif scheme == "mia":
            lam = mia_lambda(human, expert, mia_tol)
        else:
            lam = to_lambda(scheme(torch.cat([obs, pfa.theta[:, None]], -1))[:, 0])
        b = (pfa.theta * 5).long().clamp(max=4)
        oh = torch.nn.functional.one_hot(b, 5).float()
        lam_sum, lam_cnt = lam_sum + oh * lam[:, None], lam_cnt + oh
        s = base.step((lam * expert + (1 - lam) * human)[:, None])
        gap = gap + torch.stack([(human - expert) ** 2, torch.ones_like(human)], -1)
        ok, bad = s.success, s.failure
        if success_on == "learner_proxy":
            good = (gap[:, 0] / gap[:, 1].clamp(min=1)).sqrt() <= proxy_tol
            ok, bad = s.success & good, s.failure | (s.success & ~good)
        pfa.update(ok, bad)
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
        gap = torch.where((done | s.success | s.failure)[:, None], 0.0, gap)
        obs = s.obs
    gain = pfa.theta - theta0
    return {"gain": gain.mean().item(), "gain_std": gain.std().item(), "theta_final": pfa.theta.mean().item(),
            "segments_passed": succ.mean().item(), "failures": fails.mean().item(),
            "completed_attempts": attempts.mean().item(), "rescues": rescues.mean().item(),
            "points_per_attempt": (points.sum() / finished.sum().clamp(min=1)).item(),
            "lam_by_theta_bin": (lam_sum.sum(0) / lam_cnt.sum(0).clamp(min=1)).tolist(),
            "lam_low_theta": (lam_sum[:, :2].sum() / lam_cnt[:, :2].sum().clamp(min=1)).item()}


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
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    ef = load_expert_batched(a.expert, a.device)
    schemes = {s: s for s in a.schemes.split(",") if s}
    for c in a.coach:
        name, path = c.split("=")
        ac, _ = load_policy(path, a.device)
        schemes[name] = ac.act
    res = {}
    for name, sch in schemes.items():
        runs = [session(ef, sch, a.n, a.budget_s, seed=a.seed0 + k, device=a.device, success_on=a.success_on,
                        rules=a.rules)
                for k in range(a.seeds)]
        agg = {k: ci95([r[k] for r in runs]) for k in ("gain", "theta_final", "segments_passed", "failures",
                                                        "completed_attempts", "lam_low_theta", "rescues",
                                                        "points_per_attempt")}
        agg["lam_by_theta_bin"] = [round(sum(r["lam_by_theta_bin"][i] for r in runs) / len(runs), 3)
                                   for i in range(5)]
        res[name] = agg
        print(name, json.dumps({k: [round(x, 4) for x in v] if isinstance(v, tuple) else v
                                for k, v in agg.items()}), flush=True)
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"args": vars(a), "results": res}, f, indent=1)
    return res


if __name__ == "__main__":
    main()
