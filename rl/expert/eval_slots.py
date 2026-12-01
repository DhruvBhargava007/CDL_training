"""Evaluate a steering policy on slot layouts, per layout family (one attempt per env, one layout per env).

    python -m rl.expert.eval_slots --expert data/models/deploy/expert_v3.ts --n 4096 --seed 777
    python -m rl.expert.eval_slots --expert data/models/deploy/expert_v2.ts      # 25-key expert: obs[:, :25]
    python -m rl.expert.eval_slots --expert ... --trained                        # only the trained layout

Held-out layouts: lofisim.slots with --seed (training pools use seeds < 100). Rig: RigMixture (--rig mix) or one
component; driver: --speed mix|human|skill with --gear stopaware (as the v2 evaluation). Families: angle (90 /
angled), side (driver / blind), width (narrow < 3.7 <= standard < 4.3 <= wide), neighbours (none / one / both),
cones, front room. Prints JSON; --json writes it.
"""
import argparse
import json

import torch

from lofisim.slots import family
from rl.expert.evaluate import by_rig, run_episodes, summarize
from rl.expert.multi_env import make_pool, old_policy
from rl.rigs import RigMixture


def load_policy_any(path, device="cpu"):
    """(B, 32) obs -> (B,) for 25-key (old) and 32-key (v3) experts, .pt or .ts."""
    from rl.export import load_expert_batched
    f = load_expert_batched(path, device)
    if str(path).endswith(".ts"):
        import json as _j
        extra = {"spec.json": ""}
        torch.jit.load(path, map_location="cpu", _extra_files=extra)
        n = len(_j.loads(extra["spec.json"])["keys"])
    else:
        n = torch.load(path, map_location="cpu", weights_only=True)["obs_dim"]
    return f if n == 32 else old_policy(f)


def groups(specs):
    fam = [family(s) for s in specs]
    out = {}
    for key in ("angle", "side", "width", "neighbours"):
        for v in sorted({f[key] for f in fam}):
            out[f"{key}={v}"] = torch.tensor([f[key] == v for f in fam])
    cones = [(s.get("layout") or {}).get("cones", "lines") for s in specs]
    for v in sorted(set(cones)):
        out[f"cones={v}"] = torch.tensor([c == v for c in cones])
    fr = torch.tensor([(s.get("layout") or {}).get("front_room", 19.0) for s in specs])
    out["front_room<13 (tight)"], out["front_room>=13"] = fr < 13, fr >= 13
    out["large (w>5)"] = torch.tensor([s["box"]["width"] > 5.0 for s in specs])
    out["bollards"] = torch.tensor([bool((s.get("layout") or {}).get("bollards")) for s in specs])
    for a in ("90", "angled"):
        for sd in ("driver", "blind"):
            out[f"{a}/{sd}"] = torch.tensor([f["angle"] == a and f["side"] == sd for f in fam])
    return out


@torch.no_grad()
def evaluate(policy, n=4096, seed=777, device="cpu", speed="mix", gear="stopaware", rig="mix", trained=False,
             pool=None, theta=None, scenario=None):
    from rl.expert.multi_env import MultiAdapter
    if scenario:  # one fixed scenario YAML (e.g. a map-derived slot), every env on it
        import yaml

        from lofisim.multi import LayoutPool
        with open(scenario) as fh:
            pool, trained = LayoutPool([yaml.safe_load(fh)], device), True
    pool = pool or make_pool(n if not trained else 1, seed, device, include_trained=True)
    if rig == "scenario":  # the study rig (vnl56 spec) with the training steer-rate / creep / timing ranges
        from lofisim.slots import BASE
        from rl.expert.evaluate import scenario_ranges
        ranges = scenario_ranges(BASE)
    else:
        ranges = RigMixture() if rig == "mix" else RigMixture.only(rig)
    if trained:
        idx = torch.zeros(n, dtype=torch.long)
        specs = [pool.specs[0]] * n
    else:  # every random layout once (layout 0, the trained one, is excluded)
        idx = torch.arange(1, n + 1) % pool.n
        specs = [pool.specs[int(i)] for i in idx]
    ad = MultiAdapter(n, pool, device=device, seed=seed, speed=speed, ranges=ranges)
    if gear == "stopaware":
        from rl.expert.gear import use_stop_aware
        use_stop_aware(ad, seed)
    if theta is not None:
        ad.set_theta(torch.full((n,), theta, device=ad.device))
    ad.env.set_layouts(idx.to(ad.device))
    o = run_episodes(ad, lambda adapter, obs: policy(obs))
    o = {k: v.cpu() for k, v in o.items()}
    res = {"all": summarize(o)}
    res |= {f"rig={k}": v for k, v in by_rig(o).items()}
    if not trained:
        for name, m in groups(specs).items():
            if bool(m.any()):
                res[name] = summarize({k: v[m] for k, v in o.items()})
    return res, o, specs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--expert", required=True)
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--speed", choices=["human", "skill", "mix"], default="mix")
    ap.add_argument("--gear", choices=["skill", "stopaware"], default="stopaware")
    ap.add_argument("--rig", choices=["mix", "53", "28", "vnl", "hull", "scenario"], default="mix")
    ap.add_argument("--trained", action="store_true", help="only the trained layout (alley_dock_v1_vnl56)")
    ap.add_argument("--scenario", help="evaluate on this one scenario YAML (all envs)")
    ap.add_argument("--sweep-setup", action="store_true", help="success per (angle band, set-up R, lead-in)")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    pol = load_policy_any(a.expert, a.device)
    if a.sweep_setup:
        res = sweep_setup(pol, device=a.device)
        for k, v in sorted(res.items()):
            print(f"{k[0]:>13s} R {k[1]:5.1f} lead {k[2]:4.1f}: {v:.3f}")
        if a.json:
            with open(a.json, "w") as f:
                json.dump([[k[0], k[1], k[2], v] for k, v in res.items()], f)
        return res
    res, _, _ = evaluate(pol, a.n, a.seed, a.device, a.speed, a.gear, a.rig, a.trained, scenario=a.scenario)
    res["args"] = vars(a)
    print(json.dumps(res, indent=1))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)
    return res


if __name__ == "__main__":
    main()


BANDS = (("45-55", {"p_square": 0.0, "angle": (45.0, 55.0), "p_tight": 0.0}),
         ("55-65", {"p_square": 0.0, "angle": (55.0, 65.0), "p_tight": 0.0}),
         ("65-75", {"p_square": 0.0, "angle": (65.0, 75.0), "p_tight": 0.0}),
         ("90", {"p_square": 1.0, "p_tight": 0.0}),
         ("angled tight", {"p_square": 0.0, "p_tight": 1.0}),
         ("90 tight", {"p_square": 1.0, "p_tight": 1.0}))


@torch.no_grad()
def sweep_setup(policy, Rs=(14.8, 17.0, 19.0, 21.2, 23.0), leads=(-0.2, 2.0, 4.0, 6.0), bands=BANDS, per=64,
                seed=4242, device="cpu"):
    """Success of `policy` per (layout band, set-up R, lead_in), all cells in one batch. The same `per` random
    layouts per band are re-posed for every (R, lead) cell. Returns {(band, R, lead): rate}."""
    import random

    from lofisim.multi import LayoutPool
    from lofisim.slots import LayoutDist, base_spec, build_spec, sample_params
    from rl.expert.gear import use_stop_aware
    from rl.expert.multi_env import MultiAdapter
    base = base_spec()
    specs, keys = [base], []
    rng = random.Random(seed)
    for name, kw in bands:
        lps = [sample_params(rng, LayoutDist(**kw)) for _ in range(per)]
        for R in Rs:
            for L in leads:
                for lp in lps:
                    specs.append(build_spec(dict(lp, R=R, lead_in=L), base))
                    keys.append((name, R, L))
    pool = LayoutPool(specs, device)
    n = len(keys)
    ad = MultiAdapter(n, pool, device=device, seed=seed, speed="mix")
    use_stop_aware(ad, seed)
    ad.env.set_layouts(torch.arange(1, n + 1, device=ad.device))
    o = run_episodes(ad, lambda adapter, obs: policy(obs))
    s = o["success"].float().cpu()
    out = {}
    for i, k in enumerate(keys):
        out.setdefault(k, []).append(float(s[i]))
    return {k: sum(v) / len(v) for k, v in out.items()}


HANDOFF_NOISE = (0.35, 0.03, 0.045)  # m, rad, rad: uniform half-widths ~ a route tracker handoff (0.33 m, 1.5 deg,
#                                      2.4 deg hitch logged by deploy.auto at Council Bluffs, 2026-12-01)


@torch.no_grad()
def choose_setup(spec, policy, Rs=(14.8, 16.5, 17.0, 18.5, 19.0, 21.2, 23.0), leads=(-0.2, 1.0, 2.0, 4.0), per=64,
                 seed=5, device="cpu", speed="mix", start_noise=HANDOFF_NOISE):
    """Simulation-checked handoff pose for one layout: try lofisim.slots.setup_pose(spec, R=R, lead_in=L) for
    every (R, L), run `per` attempts each with the scenario's rig (training ranges for creep / steer rate / timing)
    and return (best pose (x, z, yaw, hitch), {(R, L): success}). Candidates whose rig footprint is not clear at the
    pose are skipped. start_noise: uniform handoff error half-widths (position m, tractor yaw rad, hitch rad),
    e.g. (0.35, 0.03, 0.045) for the route tracker's typical arrival error; a pose that only works from an exact
    handoff then scores low. The analytic setup_pose (R 21.2, lead -0.2) is the trained default; tight yards (e.g. the
    Council Bluffs warehouse) need another (R, L), which this finds."""
    import copy

    from lofisim import kinematics as K
    from lofisim.multi import LayoutPool, MultiDockEnv
    from lofisim.slots import setup_pose
    from rl.expert.evaluate import scenario_ranges
    from rl.expert.gear import use_stop_aware
    from rl.expert.multi_env import MultiAdapter, prune_obstacles
    base = prune_obstacles(spec)
    specs, cells = [], []
    for R in Rs:
        for L in leads:
            s = copy.deepcopy(base)
            x, z, yaw, h = setup_pose(s, R=R, lead_in=L)
            s["start"] = {"tractor_rear_axle": [x, z], "tractor_yaw": yaw, "hitch": h}
            pool1 = LayoutPool([s])
            env1 = MultiDockEnv(1, pool1)
            st = torch.tensor([[x, z, yaw, h, 0.0, 0.0]])
            if bool(env1.encroachment(env1.sc.rects(st, K.ParamRanges.nominal(s["rig"]).sample(1, "cpu")))[0]):
                continue
            specs.append(s)
            cells.append((R, L, (x, z, yaw, h)))
    if not specs:
        raise ValueError("no candidate set-up pose is clear")
    pool = LayoutPool(specs, device)
    n = per * len(specs)
    import tempfile

    import yaml
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as fh:
        yaml.safe_dump(base, fh)
    ad = MultiAdapter(n, pool, device=device, seed=seed, speed=speed, ranges=scenario_ranges(fh.name),
                      start_noise=tuple(start_noise))
    use_stop_aware(ad, seed)
    ad.env.set_layouts(torch.arange(n, device=ad.device) % len(specs))
    o = run_episodes(ad, lambda adapter, obs: policy(obs))
    s = o["success"].float().cpu().reshape(per, len(specs)).mean(0).tolist()
    table = {(c[0], c[1]): v for c, v in zip(cells, s)}
    best = max(range(len(cells)), key=lambda i: s[i])
    return cells[best][2], table
