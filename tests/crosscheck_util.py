"""Replay lofisim planner episodes through ats_bridge.scorer (rules="recover") and compare. Used by tests."""
import torch

from ats_bridge import scorer as A
from lofisim import kinematics as K
from lofisim import planner as P


def row(state, p, i, t):
    s = state[i]
    ax = K.trailer_axle(state[i:i + 1], p_i(p, i))[0].tolist()
    q = {"truck": s[:3].tolist(), "trailer": [*ax, float(K.trailer_yaw(state[i:i + 1])[0])]}
    r = {f"{b}.world.placement.{k}": v for b, qq in q.items() for k, v in zip(("x", "z", "yaw"), qq)}
    return r | {"truck.speed": float(s[K.V]), "paused_sim_us": round(t * 1e6), "trailer.connected": True}


def p_i(p, i):
    return K.Params(**{k: v[i:i + 1] for k, v in vars(p).items()})


def episodes(env, bias=None, **kw):
    """Run one planner episode per env (steering + optional per-env bias (B,), a sloppy driver); returns
    (lofisim results per env, scorer results per env)."""
    env.auto_reset = False
    env.reset()
    B, spec = env.B, env.sc.spec
    rig = A.Rig.build(spec, None)
    sc = [A.Scorer(spec, rig, "scenario", "recover") for _ in range(B)]
    t = 0.0
    for i in range(B):
        sc[i].feed(row(env.state, env.params, i, t))
    done = torch.zeros(B, dtype=torch.bool)
    res = [None] * B
    for _ in range(int(spec["failure"]["time_limit_s"] / env.dt) + 2):
        a = P.steer(env, **kw)
        if bias is not None:
            a = (a + bias).clamp(-1, 1)
        _, _, term, trunc, info = env.step(a[:, None])
        t += env.dt
        post = info["final_state"]
        for i in (~done).nonzero().flatten().tolist():
            s = sc[i]
            if s.status == "running":
                s.feed(row(post, env.params, i, t))
            if bool(info["rescued"][i]) and s.status == "failed":
                s.resume()  # both rescued: resume from the restored state, as after a drive-back
                s.feed(row(env.state, env.params, i, t))
            if bool(term[i] | trunc[i]):
                done[i] = True
                res[i] = {k: (info[k][i].item() if torch.is_tensor(info[k]) else info[k]) for k in
                          ("success", "failure", "pullups", "encroachments", "jackknifes", "rescues",
                           "penalty_points", "score", "time")}
                for k in range(1, 30):  # the scorer's C3 hold needs full intervals: a frame or so more standing
                    if s.status != "running" or not lo_success(info, i):
                        break
                    s.feed(row(post, env.params, i, t + k * env.dt))
        if bool(done.all()):
            break
    return res, [s.result() for s in sc]


def lo_success(info, i):
    return bool(info["success"][i])


OUTCOME = {0: "success", 4: "timeout", 5: "hard_stop"}


def compare(lo, sr):
    """List of (field, lofisim, scorer) mismatches."""
    bad = []
    want = "success" if lo["success"] else OUTCOME.get(int(lo["failure"]), "?")
    pairs = (("outcome", want, sr["outcome"]), ("pull_ups", lo["pullups"], sr["pull_ups"]),
             ("encroachments", lo["encroachments"], sr["encroachments"]),
             ("jackknifes", lo["jackknifes"], sr["jackknifes"]), ("rescues", lo["rescues"], sr["rescues"]))
    for k, a, b in pairs:
        if a != b:
            bad.append((k, a, b))
    return bad
