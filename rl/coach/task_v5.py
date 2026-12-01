"""The deployed task distribution for coaching (v5): start anywhere -> route to the set-up pose -> back into a
varied slot with obstacles.

    python -m rl.coach.task_v5 build --layouts 768 --starts 4 --seed 0   --out data/coach_v5/lib_train.pt
    python -m rl.coach.task_v5 build --layouts 256 --starts 4 --seed 777 --out data/coach_v5/lib_eval.pt
    python -m rl.coach.task_v5 feasible --lib data/coach_v5/lib_train.pt      # expert_v3 docking rate per layout

Episode library (a PROXY for online planning, documented): routes are planned offline with the deployed planner
(lofisim.route.Planner, the one deploy.route_drive uses) in parallel CPU processes, one per (layout, start, rig).
Layouts come from lofisim.slots.LayoutDist (slot width/depth/angle/side, parked neighbour trailers, bollards, cones,
yard shape; obstacles = the layout's neighbours and bollards, 0-4 in practice), in the canonical box frame of
lofisim.multi. Starts: anywhere in the yard (rl.expert.anywhere.sample_starts: uniform position and heading,
hitch +-0.1 rad, 0.5 m clear of the yard line, cones and obstacles, trailer not in the box). Rig: rl.rigs.RigMixture.
The route goal is the layout's set-up pose (spec start), where expert_v3 takes over. Starts with no route are kept
with path None (counted, never used). The library is saved every --save-every plans, so a cut-off keeps its work.

feasible: docking success of expert_v3 per layout from its set-up pose with a competent driver (HumanSpeed gear,
no learner), n attempts per layout; the session uses only layouts with rate >= --min-rate ("where the docking
policy can cope").
"""
import argparse
import json
import multiprocessing as mp
import random
import time
import types
from pathlib import Path

import torch


def make_layouts(n, seed):
    from lofisim.slots import LayoutDist, base_spec, canonical_spec, sample_spec
    rng = random.Random(seed)
    base = base_spec()
    return [canonical_spec(sample_spec(rng, LayoutDist(), base, name=f"slot_{seed}_{i}")) for i in range(n)]


def _plan(job):
    spec, start, prow = job
    torch.set_num_threads(1)
    from lofisim import kinematics as K
    from lofisim import scenario as S
    from lofisim.route import Planner, RouteConfig
    sc = S.load_scenario(spec)
    p = K.Params(**{k: torch.tensor([v]) for k, v in prow.items()})
    t = time.time()
    try:
        path = Planner(sc, p, RouteConfig(time_cap=8.0)).plan(torch.tensor(start[:4]))
    except Exception as e:  # noqa: BLE001  a planner crash is "no route" for that episode
        return None, f"error {e!r}", time.time() - t
    return path, "ok" if path is not None else "no_route", time.time() - t


def build(n_layouts, starts, seed, out, workers=14, save_every=256):
    from lofisim import scenario as S
    from rl.expert.anywhere import sample_starts
    from rl.rigs import RigMixture
    specs = make_layouts(n_layouts, seed)
    g = torch.Generator().manual_seed(seed + 1)
    eps = []
    for li, spec in enumerate(specs):
        sc = S.load_scenario(spec)
        p = RigMixture().sample(starts, "cpu", g)
        env = types.SimpleNamespace(sc=sc, params=p, device=torch.device("cpu"))
        st, ok = sample_starts(env, starts, g, margin=0.5)
        names = list(p.__dataclass_fields__)
        for b in range(starts):
            if bool(ok[b]):
                eps.append({"layout": li, "start": st[b].tolist(),
                            "params": {k: float(getattr(p, k)[b]) for k in names}})
    lib = {"specs": specs, "episodes": eps, "seed": seed, "planned": 0, "built": time.time()}
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    jobs = [(specs[e["layout"]], e["start"], e["params"]) for e in eps]
    t0 = time.time()
    with mp.get_context("spawn").Pool(workers) as pool:
        for i, (path, status, sec) in enumerate(pool.imap(_plan, jobs, chunksize=1)):
            eps[i]["path"], eps[i]["status"], eps[i]["plan_s"] = path, status, sec
            lib["planned"] = i + 1
            if (i + 1) % save_every == 0 or i + 1 == len(jobs):
                torch.save(lib, out)
                ok = sum(e.get("path") is not None for e in eps[:i + 1])
                print(f"  planned {i + 1}/{len(jobs)} ({ok} routes) [{time.time() - t0:.0f}s]", flush=True)
    return lib


def load(path):
    return torch.load(path, weights_only=False)


@torch.no_grad()
def feasible(lib_path, expert="data/models/deploy/expert_v3.ts", n=16, device="mps", seed=5):
    """Per layout: expert_v3 docking success from the set-up pose (HumanSpeed driver). Writes lib["feasible"]."""
    from lofisim.multi import LayoutPool
    from rl.expert.multi_env import MultiAdapter
    from rl.export import load_expert_batched
    lib = load(lib_path)
    specs = lib["specs"]
    pool = LayoutPool(specs, device)
    B = len(specs) * n
    ad = MultiAdapter(B, pool, device=device, seed=seed, speed="human", rigs=True, rules="recover")
    ad.env.auto_reset = False
    ef = load_expert_batched(expert, device)
    idx = torch.arange(len(specs), device=ad.device).repeat_interleave(n)
    ad.env.layout_weights = None
    ad.reset()
    ad.env.set_layouts(idx)
    obs = ad.reset()
    ad.env.set_layouts(idx)
    obs = ad._cat(ad.env._obs())
    done = torch.zeros(B, dtype=torch.bool, device=ad.device)
    succ = torch.zeros(B, device=ad.device)
    for _ in range(int(320 / ad.dt)):
        s = ad.step(ef(obs)[:, None])
        info = ad.last_info
        fin = (s.terminated | s.truncated) & ~done
        succ = torch.where(fin, info["success"].float(), succ)
        done |= fin
        obs = s.obs
        if bool(done.all()):
            break
    rate = succ.reshape(len(specs), n).mean(1).cpu()
    lib["feasible"] = rate.tolist()
    torch.save(lib, lib_path)
    return rate


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--layouts", type=int, default=768)
    b.add_argument("--starts", type=int, default=4)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--workers", type=int, default=14)
    b.add_argument("--out", required=True)
    f = sub.add_parser("feasible")
    f.add_argument("--lib", required=True)
    f.add_argument("--expert", default="data/models/deploy/expert_v3.ts")
    f.add_argument("--n", type=int, default=16)
    f.add_argument("--device", default="mps")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        lib = build(a.layouts, a.starts, a.seed, a.out, a.workers)
        ok = [e for e in lib["episodes"] if e.get("path") is not None]
        print(json.dumps({"episodes": len(lib["episodes"]), "routes": len(ok),
                          "mean_plan_s": sum(e["plan_s"] for e in lib["episodes"]) / len(lib["episodes"])}))
    else:
        rate = feasible(a.lib, a.expert, a.n, a.device)
        print(json.dumps({"layouts": len(rate), "mean": float(rate.mean()),
                          "frac_ge_0.75": float((rate >= 0.75).float().mean()),
                          "frac_ge_0.9": float((rate >= 0.9).float().mean())}))


if __name__ == "__main__":
    main()
