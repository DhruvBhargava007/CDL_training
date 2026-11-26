"""Hand-written geometric docking controller: steering only, uses only the state. Feasibility proof, not the expert.

Reversing: the trailer axle follows a heading field theta_des(u): a circular arc of radius R tangent to the box
centreline, linear near it. Curvature error -> desired hitch -> steering by inverting the hitch equation.
Forward (pull-up): steer the tractor onto the box centreline.
Run `python -m lofisim.planner` for the feasibility report.
"""
import argparse
import copy

import torch

from . import kinematics as K
from .env import FAIL, DockEnv
from .kinematics import ParamRanges

SETUP_DEPTH = 21.0  # m in front of the opening


def steer(env, R=16.5, k_theta=0.45, k_hitch=0.6, max_hitch=0.75, u_lin=1.5, look=2.3, f_gain=0.18, f_mix=0.6, f_max=0.25, f_turn=0.4):
    s, p, sc = env.state, env.params, env.sc
    err = sc.trailer_errors(s, p)
    u, th = err["axle_u"], err["theta"]
    u0, hitch = u, s[:, K.HITCH]
    # hitch responds over metres of travel, so act on the pose predicted `look` metres ahead at constant hitch
    k_now = -torch.tan(hitch) / p.L2
    u = u + look * torch.sin(th + k_now * look / 2)
    th = K.wrap(th + k_now * look)
    R = torch.as_tensor(R, device=u.device)
    a = u.abs()
    # inside u_lin: th = -k u joined to the arc at u_lin
    th_lin = torch.acos((1 - u_lin / R).clamp(-1, 1))
    arc = torch.acos((1 - a / R).clamp(0, 1))
    mag = torch.where(a < u_lin, th_lin * a / u_lin, arc)
    th_des = -torch.sign(u) * mag
    # feed-forward along the field: dth_des/ds = dth_des/du * sin(th)
    slope = torch.where(a < u_lin, th_lin / u_lin, torch.where(a < R, 1 / (R * torch.sin(mag).clamp(min=.05)), 0.))
    kappa = -slope * torch.sin(th) + k_theta * K.wrap(th_des - th)
    hitch_des = torch.atan(-kappa * p.L2).clamp(-max_hitch, max_hitch)
    # reverse per metre of tractor travel (v = -1): hitch' = k (des - hitch)
    w1 = (torch.sin(hitch) / p.L2 - k_hitch * (hitch_des - hitch)) / (1 - p.hitch_offset * torch.cos(hitch) / p.L2)
    rev = torch.atan(-p.L1 * w1)
    # forward: th1' = -yaw1', u' = -sin(th1) when driving out along the centreline
    t = sc.box_frame(s[:, :2])
    th1 = K.wrap(sc.into_yaw + torch.pi - s[:, K.YAW])
    # overshoot the centreline while the trailer is still off it, so that it gets pulled across
    want = (f_gain * (t[:, 0] + f_mix * u0)).clamp(-f_max, f_max)
    fwd = torch.atan(-p.L1 * f_turn * K.wrap(want - th1))
    # forward positioning before the first reverse: get onto the setup line parallel to the dock face
    side = torch.sign(t[:, 0])
    dref = -SETUP_DEPTH
    setup = side * (-torch.pi / 2 - (0.12 * (dref - t[:, 1])).clamp(-.6, .6))
    pos = torch.atan(-p.L1 * 0.5 * K.wrap(setup - th1))
    fwd = torch.where(env.human.positioning, pos, fwd)
    going_fwd = env.human.pulling | env.human.positioning if env.speed_mode == "human" else env.gear > 0
    return (torch.where(going_fwd, fwd, rev) / p.max_steer).clamp(-1, 1)


def run(env, record=False, **kw):
    """One episode per env. Returns dict of per-env results (and the (T, B, 6) states)."""
    env.auto_reset = False
    env.reset()
    B, d = env.B, env.device
    done = torch.zeros(B, dtype=torch.bool, device=d)
    out = {}
    hist, steps = [env.state.clone()], int(env.sc.spec["failure"]["time_limit_s"] / env.dt) + 1
    for _ in range(steps):
        _, _, term, trunc, info = env.step(steer(env, **kw)[:, None])
        fin = (term | trunc) & ~done
        for k in ("success", "failure", "pullups", "time", "clearance", "final_lateral", "final_heading", "depth",
                  "checkpoint", "encroachments", "jackknifes", "rescues", "penalty_points", "score"):
            if k in info:  # the last five only with rules="recover"
                out[k] = torch.where(fin, info[k], out.get(k, torch.zeros_like(info[k])))
        done |= fin
        if record:
            hist.append(env.state.clone())
        if bool(done.all()):
            break
    out["states"] = torch.stack(hist) if record else None
    return out


def summary(o):
    s = o["success"]
    f = {k: float((o["failure"] == v).float().mean()) for k, v in FAIL.items() if v}
    r = {"success": float(s.float().mean()), **f, "pullups_mean": float(o["pullups"].float().mean()),
         "no_pullup_success": float((s & (o["pullups"] == 0)).float().mean())}
    if "rescues" in o:
        r |= {"rescues_mean": float(o["rescues"].float().mean()),
              "encroach_mean": float(o["encroachments"].float().mean()),
              "clean_success": float((s & (o["encroachments"] == 0) & (o["rescues"] == 0)).float().mean()),
              "score_mean": float(o["score"].float().mean())}
    if bool(s.any()):
        r |= {"min_clearance": float(o["clearance"][s].min()), "time_mean": float(o["time"][s].mean()),
              "max_lateral": float(o["final_lateral"][s].abs().max()),
              "max_heading_deg": float(torch.rad2deg(o["final_heading"][s].abs().max()))}
    return {k: round(v, 3) for k, v in r.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=2048)
    ap.add_argument("--png")
    a = ap.parse_args()
    env = DockEnv(1)
    rig, spec = env.sc.spec["rig"], env.sc.spec
    o = run(env, record=True)
    print("nominal:", summary(o))
    if a.png:
        from .render import render
        render(env.sc, env.params, o["states"][:, 0], a.png)
    cases = {
        "start noise +-0.5 m, 2 deg, 2 deg": (ParamRanges.nominal(rig), (.5, .035, .035)),
        "domain randomized": (ParamRanges.randomized(rig), (0., 0., 0.)),
        "both": (ParamRanges.randomized(rig), (.5, .035, .035)),
        "creep 3 m/s, keyboard-rate steering": (ParamRanges.nominal(rig, creep_rev=3.0), (0., 0., 0.)),
    }
    for name, at, kw in (("misaligned start (26, 16)", [26., 16., 0.], {}),
                         ("start (14, 19) with 18 m forward positioning", [14., 19., .0],
                          {"human": {"position": (18., 18.)}})):
        sp = copy.deepcopy(spec)
        sp["start"]["tractor_rear_axle"] = at[:2]
        sp["start"]["tractor_yaw"] += at[2]
        print(f"{name}:", summary(run(DockEnv(1, scenario=sp, **kw))))
    for name, (r, nz) in cases.items():
        print(f"{name}:", summary(run(DockEnv(a.n, ranges=r, start_noise=nz))))
    old = copy.deepcopy(spec)
    old["start"]["tractor_rear_axle"] = [18.0, 10.0]
    R = torch.linspace(5, 20, a.n)
    print("original start (18, 10), R swept 5..20:", summary(run(DockEnv(a.n, scenario=old), R=R, max_hitch=.85)))


if __name__ == "__main__":
    main()
