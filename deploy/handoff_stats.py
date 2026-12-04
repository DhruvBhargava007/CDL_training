"""Handoff error distribution of the route phase (deploy.route_drive.drive_route) from many random starts, on the
in-process fake ATS (deploy.fake_ats: lofisim kinematics, position steering; no game, no ports).

    uv run --no-sync python -m deploy.handoff_stats --scenario scenarios/<anchored>.yaml --n 40 [--no-precise]
        [--json out.json]

Starts: tractor rear axle uniform in the yard, yaw uniform, |hitch| <= 0.1 rad, the rig clear of everything by
0.5 m and its trailer rear not in the box (rl.expert.anywhere.sample_starts). Reports status counts and the
p50 / p95 / max of the handoff error (position m, yaw deg, hitch deg) of the routes that arrived. The real-game-like
rate-steering fake (deploy.fake_server) is measured separately with deploy.expert runs (see the logs' handoff line).
"""
import argparse
import json
import math
from pathlib import Path

import torch


def quiet(*_):
    pass


def measure(spec, n=40, seed=0, precise=True, show=print, cfg=None):
    from dataclasses import replace

    from deploy.dock import DockObs, driver_config
    from deploy.fake_ats import FakeATS
    from deploy.route_drive import RouteDriveConfig, drive_route
    from deploy.virtual import start_pose_world, to_world
    from lofisim import DockEnv
    from lofisim.kinematics import ParamRanges
    from rl.expert.anywhere import sample_starts
    cfg = replace(cfg or RouteDriveConfig(), precise=precise, final_run=(cfg or RouteDriveConfig()).final_run
                  if precise else 0.0)
    r = spec["rig"]
    x, z, yaw = start_pose_world(spec)
    w = FakeATS(x=x, z=z, yaw=yaw, hitch=0.0, L1=r["tractor"]["L1"], hitch_offset=r["tractor"]["hitch_offset"],
                L2=r["trailer"]["L2"], max_steer=r["max_steer"])
    d = w.driver(driver_config(spec), show=quiet)
    from deploy.virtual import geofence
    d.anchor = geofence(spec)[0]
    d.arm()
    ctx = DockObs(spec, w.tel.configs)
    env = DockEnv(n, scenario=spec, ranges=ParamRanges.nominal(spec["rig"]))
    starts, ok = sample_starts(env, n, torch.Generator().manual_seed(seed))
    o = spec["world_origin"]
    res = []
    for i in range(n):
        if not bool(ok[i]):
            continue
        sx, sz, syaw, sh = (float(v) for v in starts[i, :4])
        wx, wz = to_world((o["x"], o["z"], o["yaw"]), sx, sz)
        w.state = torch.tensor([[wx, wz, syaw + o["yaw"], sh, 0.0, 0.0]])
        w.frame()
        msgs = []
        out = drive_route(d, ctx, None, cfg, show=msgs.append)
        e = out.get("error") or {}
        res.append({"start": [round(v, 2) for v in (sx, sz, syaw, sh)], "status": out["status"],
                    "pos_m": e.get("pos_m"), "yaw_deg": e.get("yaw_deg"), "hitch_deg": e.get("hitch_deg"),
                    "time_s": round(out.get("time_s", 0.0), 1), "drive_s": round(out.get("drive_s", 0.0), 1), "precise": [m.strip() for m in msgs if "precise" in m]})
        show(f"  {i}: {out['status']} {e}")
    d.close()
    return res


def summarize(res):
    ok = [r for r in res if r["status"] == "ok" and r["pos_m"] is not None]
    out = {"n": len(res), "status": {s: sum(r["status"] == s for r in res) for s in {r["status"] for r in res}}}
    for k in ("pos_m", "yaw_deg", "hitch_deg"):
        v = torch.tensor([abs(r[k]) for r in ok]) if ok else torch.zeros(0)
        if v.numel():
            out[k] = {"p50": round(float(v.quantile(0.5)), 3), "p95": round(float(v.quantile(0.95)), 3),
                      "max": round(float(v.max()), 3), "mean": round(float(v.mean()), 3)}
    if ok:
        out["within_0.15m_1deg_1deg"] = round(sum(r["pos_m"] <= 0.15 and abs(r["yaw_deg"]) <= 1.0 and
                                                  abs(r["hitch_deg"]) <= 1.0 for r in ok) / len(ok), 3)
        out["time_s_mean"] = round(sum(r["time_s"] for r in ok) / len(ok), 1)
        dr = torch.tensor([r.get("drive_s", 0.0) for r in ok])
        out["drive_s"] = {"p50": round(float(dr.quantile(0.5)), 1), "p95": round(float(dr.quantile(0.95)), 1)}
    return out


NOISE_FILE = Path(__file__).resolve().parents[1] / "data/route/handoff_noise.json"


def write_noise(json_files, log_files=(), out=NOISE_FILE):
    """Collect measured |handoff errors| (pos m, yaw rad, hitch rad) of arrived routes from handoff_stats JSONs
    and deploy logs ('handoff to the expert at ..., error {...}' lines, e.g. fake-game runs) into the JSON that
    rl.expert.eval_slots.choose_setup samples its handoff noise from."""
    import ast
    import re
    samples, src = [], []
    for f in json_files:
        for r in json.loads(Path(f).read_text())["runs"]:
            if r["status"] == "ok" and r["pos_m"] is not None:
                samples.append([r["pos_m"], math.radians(abs(r["yaw_deg"])), math.radians(abs(r["hitch_deg"]))])
        src.append(str(f))
    for f in log_files:
        for m in re.finditer(r"handoff to the expert at [0-9.]+ s, error (\{[^}]*\})", Path(f).read_text()):
            e = ast.literal_eval(m.group(1))
            samples.append([e["pos_m"], math.radians(abs(e["yaw_deg"])), math.radians(abs(e["hitch_deg"]))])
        src.append(str(f))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    v = torch.tensor(samples)
    meta = {"n": len(samples), "sources": src, "p95": [round(float(x), 4) for x in v.quantile(0.95, 0)],
            "units": "pos m, yaw rad, hitch rad (absolute values)",
            "made_by": "deploy.handoff_stats --write-noise", "samples": [[round(x, 5) for x in r] for r in samples]}
    out.write_text(json.dumps(meta, indent=1))
    return meta


def main(argv=None):
    import yaml
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-precise", action="store_true", help="the route phase without the precision approach")
    ap.add_argument("--json")
    ap.add_argument("--write-noise", nargs="+", metavar="FILE", help="build data/route/handoff_noise.json from "
                    "handoff_stats JSONs and deploy logs (*.log) instead of measuring")
    a = ap.parse_args(argv)
    if a.write_noise:
        js = [f for f in a.write_noise if f.endswith(".json")]
        lg = [f for f in a.write_noise if not f.endswith(".json")]
        meta = write_noise(js, lg)
        print(json.dumps({k: v for k, v in meta.items() if k != "samples"}, indent=1))
        return meta
    torch.set_num_threads(4)
    with open(a.scenario) as fh:
        spec = yaml.safe_load(fh)
    res = measure(spec, a.n, a.seed, not a.no_precise)
    s = summarize(res)
    print(json.dumps(s, indent=1))
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"summary": s, "runs": res, "args": vars(a)}, f, indent=1)
    return s


if __name__ == "__main__":
    main()
