"""Held-out evaluation of a steering policy (trained expert or the lofisim planner), one attempt per env.

python -m rl.expert.evaluate --expert data/models/expert.pt --n 2048 --rig mix --speed mix --seed 1000
python -m rl.expert.evaluate --expert data/models/deploy/expert.ts --scenario scenarios/<bay>.yaml --n 256
    --gear stopaware: SkillGear with a coast-aware stop (rl/expert/gear.py); the default "skill" is unchanged
    (any scenario YAML; --rig then defaults to "scenario": that spec's rig, with the training creep/steer-rate ranges)
"""
import argparse
import json

import torch

FAIL_NAMES = ("yard", "cone", "hitch", "timeout", "hard_stop")
RECOVER_KEYS = ("rescues", "penalty_points", "score", "encroachments", "jackknifes")


@torch.no_grad()
def run_episodes(adapter, policy):
    """policy(adapter, obs) -> (B,) steering. Returns per-env tensors of the first finished attempt."""
    env = adapter.env
    env.auto_reset = False
    obs = adapter.reset()
    B, d = adapter.num_envs, adapter.device
    done = torch.zeros(B, dtype=torch.bool, device=d)
    keys = ("success", "failure", "pullups", "time", "clearance", "final_lateral", "final_heading")
    out = {}
    steps = int(env.sc.spec["failure"]["time_limit_s"] / env.dt) + 1
    for _ in range(steps):
        s = adapter.step(policy(adapter, obs).reshape(B, 1))
        info = adapter.last_info
        fin = (s.terminated | s.truncated) & ~done
        for k in keys + tuple(k for k in RECOVER_KEYS if k in info):
            out[k] = torch.where(fin, info[k], out.get(k, torch.zeros_like(info[k])))
        done |= fin
        obs = s.obs
        if bool(done.all()):
            break
    out["L1"], out["L2"] = adapter.env.params.L1.clone(), adapter.env.params.L2.clone()
    return out


def summarize(o):
    s = o["success"]
    r = {"n": int(s.numel()), "success": float(s.float().mean())}
    for i, k in enumerate(FAIL_NAMES, 1):
        r[f"fail_{k}"] = float((o["failure"] == i).float().mean())
    r["pullups_mean"] = float(o["pullups"].float().mean())
    if "rescues" in o:  # rules="recover": penalty events, rescues and the CDL-style score
        for k in ("rescues", "encroachments", "jackknifes", "penalty_points"):
            r[f"{k}_mean"] = float(o[k].float().mean())
        r["clean_success"] = float((s & (o["rescues"] == 0)).float().mean())
        if bool(s.any()):
            r["score_mean_success"] = float(o["score"][s].float().mean())
    if bool(s.any()):
        r |= {"time_mean_s": float(o["time"][s].mean()), "time_p90_s": float(o["time"][s].quantile(.9)),
              "final_lat_mean_m": float(o["final_lateral"][s].abs().mean()),
              "final_head_mean_deg": float(torch.rad2deg(o["final_heading"][s].abs().mean())),
              "min_clearance_m": float(o["clearance"][s].min()),
              "clearance_p05_m": float(o["clearance"][s].quantile(.05))}
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}


def by_rig(o):
    short, vnl = o["L2"] < 9.5, (o["L2"] >= 9.5) & (o["L1"] < 5.2)  # VNL-like: short wheelbase, 53 ft
    return {name: summarize({k: v[m] for k, v in o.items()}) for name, m in
            (("28ft", short), ("vnl_53ft", vnl), ("prov_53ft", ~short & ~vnl)) if bool(m.any())}


def planner(adapter, _obs):
    return adapter.planner_expert(None)


def expert_obs_dim(path):
    """Number of observation keys of an expert checkpoint (.pt) or export (.ts): 25 (EXPERT_KEYS) or 32 (v3)."""
    if str(path).endswith(".ts"):
        extra = {"spec.json": ""}
        torch.jit.load(str(path), map_location="cpu", _extra_files=extra)
        return len(json.loads(extra["spec.json"])["keys"])
    return int(torch.load(path, map_location="cpu", weights_only=True)["obs_dim"])


def policy_from(path):
    """policy(adapter, obs) -> (B,) steering. A 32-key slot-shape expert (expert_v3, rl.expert.train_slots) on a
    plain DockAdapter (25-key obs) gets the 7 lofisim.multi.LAYOUT_OBS columns computed from the adapter's
    scenario (lofisim.multi.LayoutObs); on a MultiAdapter (32-key obs) it reads them directly."""
    if path == "planner":
        return planner
    from rl.export import load_expert_batched
    f = load_expert_batched(path)
    if expert_obs_dim(path) == 25:
        return lambda adapter, obs: f(obs[:, :25])
    cache = {}

    def v3(adapter, obs):
        if obs.shape[1] >= 32:
            return f(obs[:, :32])
        from lofisim.multi import LayoutObs
        env = adapter.env
        key = id(env.sc)
        if key not in cache:
            cache.clear()
            cache[key] = LayoutObs(env.sc.spec, env.device)
        return f(torch.cat([obs[:, :25], cache[key](env.state, env.params)], -1))
    return v3


def scenario_ranges(path=None):
    """The spec's rig (L1, hitch, L2, max steer fixed) with RigMixture's steer-rate, creep and timing ranges."""
    from lofisim.kinematics import ParamRanges
    from lofisim.scenario import DEFAULT, load_scenario
    from rl.rigs import RigMixture
    rig, m = load_scenario(path or DEFAULT).spec["rig"], RigMixture()
    ms = rig["max_steer"]
    return ParamRanges.nominal(rig, steer_rate=tuple(v * ms for v in m.steer_rate_norm), creep_rev=m.creep_rev,
                               creep_fwd=m.creep_fwd, speed_tau=m.speed_tau, accel_max=m.accel_max,
                               shift_delay=m.shift_delay)


def main(argv=None):
    from rl.adapter import DockAdapter
    ap = argparse.ArgumentParser()
    ap.add_argument("--expert", default="planner")
    ap.add_argument("--n", type=int, default=2048)
    ap.add_argument("--speed", choices=["human", "skill", "mix"], default="mix")
    ap.add_argument("--rig", choices=["mix", "53", "28", "vnl", "hull", "scenario"], default=None,
                    help="default: mix, or scenario when --scenario is given")
    ap.add_argument("--scenario", help="scenario YAML (default: lofisim's, scenarios/alley_dock_v1.yaml)")
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--rules", choices=["recover", "terminate"], default="recover")
    ap.add_argument("--theta", type=float, help="fixed driver skill for the SkillGear gear model")
    ap.add_argument("--gear", choices=["skill", "stopaware"], default="skill",
                    help="novice gear model for --speed skill/mix; stopaware: rl.expert.gear.StopAwareGear")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    from rl.rigs import RigMixture
    a.rig = a.rig or ("scenario" if a.scenario else "mix")
    kw = {"scenario": a.scenario} if a.scenario else {}
    if a.rig == "scenario":
        ranges = scenario_ranges(a.scenario)
    else:
        ranges = RigMixture() if a.rig == "mix" else RigMixture.only(a.rig)
    ad = DockAdapter(a.n, seed=a.seed, rigs=True, ranges=ranges, speed=a.speed, rules=a.rules, **kw)
    if a.gear == "stopaware":
        from rl.expert.gear import use_stop_aware
        use_stop_aware(ad, a.seed)
    if a.theta is not None:
        ad.set_theta(torch.full((a.n,), a.theta, device=ad.device))
    o = run_episodes(ad, policy_from(a.expert))
    res = {"all": summarize(o), **by_rig(o), "args": vars(a)}
    print(json.dumps(res, indent=1))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)
    return res


if __name__ == "__main__":
    main()
