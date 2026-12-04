"""Fit the coach v4 skill belief (deploy.belief.fit_filter) on SIMULATED learners and report its accuracy.

    python -m rl.coach.fit_belief_v4 --expert data/models/deploy/expert.ts --out data/models/deploy/coach_v4_belief.json

Data: PopSim over the "train" population with theta0 ~ U[0, 1] and, per learner, a random coaching rule (constant
lam ~ U[0, 0.8] or MIA with tol ~ U[0.05, 0.3]) so the lam coefficient is identifiable. Every pass the tracker
detects gives a row {segment, theta (true skill during the segment), lam, gap_rms, time_s}; consecutive passes of
one learner give the transition pairs. A second, independent run evaluates the fitted filter: RMSE of the belief
mean vs the true theta over the session, against a constant estimate. To refit from humans see deploy/belief.py.
"""
import argparse
import json
import time

import torch

from deploy.belief import fit_filter, save_filter
from rl.coach.baselines import mia_lambda
from rl.coach.session_v4 import PopSim


def _rule(sim, gen):
    n, d = sim.n, sim.device
    kind = torch.rand(n, generator=gen, device=d) < 0.5
    const = 0.8 * torch.rand(n, generator=gen, device=d)
    tol = 0.05 + 0.25 * torch.rand(n, generator=gen, device=d)
    return lambda ctx: torch.where(kind, const, mia_lambda(ctx["h"], ctx["e"], tol))


@torch.no_grad()
def collect(expert_fn, n, seconds, device, seed, params=None, task="v4", lib=None):
    """Returns (rows, pairs, track) where track = per-tick (belief mean, true theta) samples (every 10 s)."""
    if task == "v5":
        from rl.coach.session_v5 import PopSimV5
        sim = PopSimV5(n, expert_fn, "train", device, seed, params, lib=lib)
    else:
        sim = PopSim(n, expert_fn, family="train", device=device, seed=seed, belief_params=params)
    g = torch.Generator(sim.device).manual_seed(seed + 7)
    sim.pop.theta = torch.rand(n, generator=g, device=sim.device)
    sim.base.set_theta(sim.pop.theta_perf)
    rule = _rule(sim, g)
    rows, last_theta = [], torch.full((n,), float("nan"), device=sim.device)
    pairs, track = [], []
    bel = sim.tracker.belief
    orig = bel.update
    theta_prev = sim.pop.theta.clone()

    def spy(mask, seg, y_gap, y_time, lam):
        m = mask.clone()
        if bool(m.any()):
            th = theta_prev[m]
            rows.append(torch.stack([seg[m].float(), th, lam[m], (y_gap[m].exp() - 0.01).clamp(min=0),
                                     y_time[m].exp()], -1).cpu())
            lt = last_theta[m]
            ok = torch.isfinite(lt)
            pairs.append(torch.stack([lt[ok], th[ok]], -1).cpu())
            last_theta[m] = th
        orig(mask, seg, y_gap, y_time, lam)

    bel.update = spy
    for t in range(int(seconds / sim.dt)):
        ctx = sim.observe()
        theta_prev = sim.pop.theta.clone()
        sim.apply(rule(ctx))
        if t % 100 == 0:
            mu, _ = bel.mean_std()
            track.append(torch.stack([mu, sim.pop.theta], -1).cpu())
    rows = torch.cat(rows).numpy()
    names = ("segment", "theta", "lam", "gap_rms", "time_s")
    return [dict(zip(names, r.tolist())) for r in rows], torch.cat(pairs).numpy().tolist(), torch.stack(track)


def main(argv=None):
    from rl.export import load_expert_batched
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["v4", "v5"], default="v4")
    ap.add_argument("--lib", default="data/coach_v5/lib_train.pt")
    ap.add_argument("--expert", help="default: expert.ts (v4) / expert_v3.ts (v5)")
    ap.add_argument("--n", type=int, default=16384)
    ap.add_argument("--seconds", type=float, default=1800.0)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--seed", type=int, default=321)
    ap.add_argument("--out", default="data/models/deploy/coach_v4_belief.json")
    ap.add_argument("--report")
    a = ap.parse_args(argv)
    torch.set_num_threads(16)
    a.expert = a.expert or ("data/models/deploy/expert_v3.ts" if a.task == "v5" else "data/models/deploy/expert.ts")
    ef = load_expert_batched(a.expert, a.device)
    t0 = time.time()
    rows, pairs, _ = collect(ef, a.n, a.seconds, a.device, a.seed, task=a.task, lib=a.lib)
    params = fit_filter(rows, pairs, source=f"simulated: rl.coach.fit_belief_v4 seed {a.seed}, {a.n} learners, "
                                            f"{a.seconds:.0f} s, expert {a.expert}")
    save_filter(params, a.out)
    print(f"fit on {len(rows)} passes, {len(pairs)} pairs [{time.time() - t0:.0f}s]", json.dumps(params)[:600])
    # held-out evaluation with the fitted filter
    _, _, track = collect(ef, a.n // 2, a.seconds, a.device, a.seed + 1000, params, a.task, a.lib)
    mu, th = track[..., 0], track[..., 1]
    rmse_t = ((mu - th) ** 2).mean(1).sqrt()
    const = ((th.mean() - th) ** 2).mean(1).sqrt()
    rep = {"rmse_by_time_s": {int(i * 10): round(float(v), 4) for i, v in enumerate(rmse_t) if i % 12 == 0},
           "rmse_mean": float(rmse_t.mean()), "rmse_last_10min": float(rmse_t[-60:].mean()),
           "constant_estimate_rmse": float(const.mean()), "corr_last": float(torch.corrcoef(
               torch.stack([mu[-1], th[-1]]))[0, 1]),
           "n_rows": len(rows), "elapsed_s": time.time() - t0, "device": a.device}
    print(json.dumps(rep, indent=1))
    if a.report:
        with open(a.report, "w") as f:
            json.dump(rep, f, indent=1)
    return params, rep


if __name__ == "__main__":
    main()
