"""Fixed-lambda sweep: simulated skill gain per theta band for constant lam (does lam trade off against learning?).

python -m rl.coach.sweep --expert data/models/deploy/expert.ts --pfa-model guidance --json data/runs/coach_v2/sweep.json

Each (band, lam) cell is one evaluate.session() with theta0 ~ U[band] and the same seed (common random numbers).
"""
import argparse
import json
import time

import torch

from rl.coach.evaluate import session


def constant(lam):
    raw = 2 * lam - 1  # inverse of env.to_lambda
    return lambda o: torch.full((o.shape[0], 1), raw, device=o.device)


def main(argv=None):
    from rl.export import load_expert_batched
    ap = argparse.ArgumentParser()
    ap.add_argument("--expert", required=True)
    ap.add_argument("--pfa-model", choices=["paper", "guidance"], default="guidance")
    ap.add_argument("--lams", default="0,0.1,0.25,0.5,0.75,1")
    ap.add_argument("--bands", default="0:0.2,0.4:0.6,0.8:1")
    ap.add_argument("--n", type=int, default=8192)
    ap.add_argument("--budget-s", type=float, default=600.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--gear", choices=["stopaware", "skill"], default="stopaware")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    ef = load_expert_batched(a.expert, a.device)
    bands = [tuple(float(x) for x in b.split(":")) for b in a.bands.split(",")]
    res, t0 = {}, time.time()
    for band in bands:
        for lam in (float(x) for x in a.lams.split(",")):
            r = session(ef, constant(lam), n=a.n, budget_s=a.budget_s, theta_range=band, seed=a.seed,
                        device=a.device, pfa_model=a.pfa_model, gear=a.gear)
            res[f"{band}|{lam}"] = r
            print(band, lam, {k: round(r[k], 4) for k in ("gain", "segments_passed", "failures", "mean_credit")},
                  f"[{time.time() - t0:.0f}s]", flush=True)
            if a.json:
                with open(a.json, "w") as f:
                    json.dump({"args": vars(a), "results": res}, f, indent=1)
    return res


if __name__ == "__main__":
    main()
