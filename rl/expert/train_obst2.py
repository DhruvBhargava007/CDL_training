"""expert_v4b: obstacle-aware expert with a direction head, DAgger onto the privileged search teacher
(rl.expert.teacher_search.SearchTeacher). New files only; reuses train_obst / train_slots by import.

    uv run --no-sync python -m rl.expert.train_obst2 --resume data/models/expert_v4.pt --out data/models/expert_v4b.pt
    uv run --no-sync python -m rl.expert.train_obst2 --export data/models/expert_v4b.pt --ts data/models/deploy/expert_v4b.ts

Student: the 48-input steering actor (warm start: expert_v4, itself expert_v3_1 widened) plus a direction head
(48 -> 128 -> 128 -> 3 logits for reverse / stop / forward, on the same normalized observation, new). Contract
"expert_v4b": the TorchScript module's forward(obs) is the steering command (the expert_v4 contract unchanged);
direction(obs) returns -1 / 0 / +1 (the gear the expert wants). Callers that ignore direction() get v4 behaviour
with the scripted gear rule.

DAgger round: the student drives (steering: its actor, direction: its head; with probability beta per step the
base expert's steering and the scripted gear rule instead), states are collected; every `label_every` steps the
states near an obstacle (nearest obstacle < `near` m) or close to the yard edge are labelled by the search teacher
(steering + direction of the best simulated plan), the rest by the base expert / gear rule (subsampled). Steering:
MSE; direction: cross-entropy. Data from the last `keep` rounds.

Layouts: lofisim.multi_obst (obstacles beside the box mouth, random yard objects), tight yards oversampled, handoff
noise from the precise handoff (start noise +-0.3 m, +-4 deg yaw, +-4.6 deg hitch) and a random extra steering lag of
0-0.6 s per attempt (--steer-delay; the plan env of the teacher uses the same lag).
"""
import argparse
import json
import time

import torch
from torch import nn

from lofisim.multi import LayoutPool
from lofisim.rays import RAY_KEYS
from rl.expert.teacher_search import DirOverride, SearchTeacher
from rl.expert.train_obst import N_V3, ObstAdapter, v4_keys

I_NEAR = N_V3 + RAY_KEYS.index("near_dist")
I_YARD = N_V3 - 1  # lofisim.multi LAYOUT_OBS yard_clearance (last of the 32 v3 keys)


class DirHead(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n, 128), nn.ELU(), nn.Linear(128, 128), nn.ELU(), nn.Linear(128, 3))

    def forward(self, z):
        return self.net(z)


class _PolicyV4b(nn.Module):
    """TorchScript: forward(x) = steering (as rl.export._Policy), direction(x) = -1 / 0 / +1."""

    def __init__(self, mean, var, clip: float, actor, head):
        super().__init__()
        self.register_buffer("mean", mean.clone())
        self.register_buffer("std", (var + 1e-6).sqrt())
        self.clip = clip
        self.actor = actor
        self.head = head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = ((x - self.mean) / self.std).clamp(-self.clip, self.clip)
        return self.actor(z)[:, 0].clamp(-1.0, 1.0)

    @torch.jit.export
    def direction(self, x: torch.Tensor) -> torch.Tensor:
        z = ((x - self.mean) / self.std).clamp(-self.clip, self.clip)
        return self.head(z).argmax(-1) - 1


def load_student(path, device):
    from rl.ppo import load_policy
    ac, meta = load_policy(path, device)
    ac.requires_grad_(True).train()
    k = torch.load(path, map_location=device, weights_only=True)
    head = DirHead(ac.norm.mean.numel()).to(device)
    if "dir_head" in k:
        head.load_state_dict(k["dir_head"])
    return ac, head, k, meta


def save_student(path, ac, head, k, **meta):
    out = dict(k)
    out["model"] = ac.state_dict()
    out["dir_head"] = head.state_dict()
    out["meta"] = {**k.get("meta", {}), **meta}
    torch.save(out, path)


def export_v4b(ckpt, out):
    ac, head, _, meta = load_student(ckpt, "cpu")
    ac.eval().requires_grad_(False)
    head.eval().requires_grad_(False)
    keys = v4_keys()
    m = torch.jit.script(_PolicyV4b(ac.norm.mean, ac.norm.var, ac.norm.clip, ac.actor, head).eval())
    spec = {"kind": "expert", "keys": keys, "source": str(ckpt), "meta": meta, "contract": "expert_v4b",
            "direction": True}
    torch.jit.save(m, out, _extra_files={"spec.json": json.dumps(spec)})
    return spec


def eval_all(experts, n=2048, device="mps", seed=2, cases=None, log=print, steer_delay=None):
    """Same layouts / cases as rl.expert.train_obst --eval, scripted gear rule (speed "human"); experts whose .ts
    declares direction (expert_v4b) choose the direction themselves. {expert: {case: result}}."""
    from lofisim.slots import LayoutDist
    from rl.expert.train_obst import council_bluffs_spec, evaluate
    noise = (0.4, 0.105, 0.14)
    allc = {"no_obstacles": (lambda: obstacle_specs_(n, 777, p_obst=0.0), None),
            "obstacles": (lambda: obstacle_specs_(n, 777, p_obst=1.0), None),
            "tight_noisy": (lambda: obstacle_specs_(n // 2, 778, dist=LayoutDist(p_tight=1.0), p_obst=0.5), noise),
            "council_bluffs_noisy": (lambda: [council_bluffs_spec()] * max(n // 4, 64), noise),
            "original": (lambda: obstacle_specs_(0, 1, p_obst=0.0) * max(n // 4, 64), None)}
    out = {}
    for name, (mk, nz) in allc.items():
        if cases and name not in cases:
            continue
        pool = LayoutPool(mk(), device, 24)
        for ex in experts:
            kw = {"start_noise": nz} if nz else {}
            ad = ObstAdapter(pool.n, pool, device=device, seed=seed, speed="human", steer_delay=steer_delay, **kw)
            pol, dfn = policy_any(ex, device)
            if dfn is not None:
                over = DirOverride(ad.env.human, ad.num_envs, device)
                ad.env.human = over
                inner = pol

                def pol(obs, inner=inner, over=over, dfn=dfn):
                    over.use[:] = True
                    over.dir = dfn(obs)
                    return inner(obs)
            out.setdefault(ex, {})[name] = evaluate(pol, ad)
            log(f"{ex} {name}: {out[ex][name]}")
    return out


def obstacle_specs_(*a, **kw):
    from lofisim.multi_obst import obstacle_specs
    return obstacle_specs(*a, **kw)


def policy_any(path, device):
    """(steering fn obs48 -> (B,), direction fn or None) for 32-key (v3), 48-key (v4) and v4b experts."""
    from rl.export import load_expert_batched
    if str(path).endswith(".ts"):
        extra = {"spec.json": ""}
        m = torch.jit.load(path, map_location=device, _extra_files=extra)
        spec = json.loads(extra["spec.json"])
        n = len(spec["keys"])
        f = lambda obs: m(obs[:, :n])
        d = (lambda obs: m.direction(obs[:, :n])) if spec.get("direction") else None
        return f, d
    k = torch.load(path, map_location="cpu", weights_only=True)
    f = load_expert_batched(path, device)
    n = k["obs_dim"]
    return (lambda obs: f(obs[:, :n])), None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", default="data/models/expert_v4.pt")
    ap.add_argument("--base", default="data/models/deploy/expert_v3_1.ts", help="plans' expert (32 keys)")
    ap.add_argument("--out", default="data/models/expert_v4b.pt")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--num-envs", type=int, default=4096)
    ap.add_argument("--pool", type=int, default=4096)
    ap.add_argument("--pool-seed", type=int, default=21)
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--steps", type=int, default=96)
    ap.add_argument("--label-every", type=int, default=16)
    ap.add_argument("--near", type=float, default=8.0)
    ap.add_argument("--cheap-frac", type=float, default=0.25, help="share of far-from-obstacle states kept")
    ap.add_argument("--horizon", type=float, default=30.0)
    ap.add_argument("--keep", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--dir-coef", type=float, default=0.5)
    ap.add_argument("--p-tight", type=float, default=0.4)
    ap.add_argument("--start-noise", type=float, nargs=3, default=(0.3, 0.07, 0.08),
                    help="set-up pose noise half-widths (m, yaw, hitch): the precise handoff measured p95 0.1 m / "
                         "1.9 deg / 1.9 deg (data/route/handoff_noise.json), tails to 3.3 / 4.6 deg: kept wider")
    ap.add_argument("--steer-delay", type=float, nargs=2, default=(0.0, 0.6),
                    help="extra steering lag per attempt, uniform s (deploy lags lofisim by ~0.5 s)")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--eval", nargs="*", help="evaluate these experts (.ts/.pt) and exit")
    ap.add_argument("--eval-n", type=int, default=2048)
    ap.add_argument("--eval-delay", action="store_true", help="--eval with the random --steer-delay")
    ap.add_argument("--cases", nargs="*")
    ap.add_argument("--json")
    ap.add_argument("--export")
    ap.add_argument("--ts")
    a = ap.parse_args(argv)
    if a.export:
        print(json.dumps(export_v4b(a.export, a.ts)["contract"]))
        return
    torch.set_num_threads(a.threads)
    if a.eval:
        res = eval_all(a.eval, a.eval_n, a.device, cases=a.cases,
                       steer_delay=tuple(a.steer_delay) if a.eval_delay else None)
        print(json.dumps(res))
        if a.json:
            with open(a.json, "w") as fh:
                json.dump(res, fh, indent=1)
        return
    from lofisim.multi_obst import obstacle_specs
    from lofisim.slots import LayoutDist
    from rl.export import load_expert_batched
    t0 = time.time()

    def log(m):
        print(f"[{time.time() - t0:.0f}s] {m}", flush=True)
    dev = a.device
    pool = LayoutPool(obstacle_specs(a.pool, a.pool_seed, dist=LayoutDist(p_tight=a.p_tight)), dev, 24)
    ad = ObstAdapter(a.num_envs, pool, device=dev, seed=a.seed, speed="human", start_noise=tuple(a.start_noise),
                     steer_delay=tuple(a.steer_delay) if a.steer_delay[1] > 0 else None)
    ad.set_mix(0.05)
    over = DirOverride(ad.env.human, a.num_envs, dev)
    ad.env.human = over
    f32 = load_expert_batched(a.base, dev)
    teacher = SearchTeacher(pool, f32, dev, horizon_s=a.horizon)
    ac, head, ck, _ = load_student(a.resume, dev)
    opt = torch.optim.Adam(list(ac.actor.parameters()) + list(head.parameters()), lr=a.lr)
    log(f"pool {pool.n}, student {a.resume}")
    buf = []
    obs = ad.reset()
    for r in range(a.rounds):
        beta = max(0.0, 1.0 - r / max(1, a.rounds * 0.5))
        O, S, D = [], [], []
        stats = torch.zeros(len(("continue", "pullup", "steer_minus", "steer_plus")))
        tr = time.time()
        with torch.no_grad():
            for t in range(a.steps):
                z = ac.norm(obs)
                st = ac.actor(z)[:, 0].clamp(-1, 1)
                dr = head(z).argmax(-1) - 1
                base = f32(obs[:, :N_V3]).reshape(-1).clamp(-1, 1)
                mix = torch.rand(a.num_envs, device=dev) < beta
                over.use = ~mix
                over.dir = dr
                if t % a.label_every == 0:
                    near = (obs[:, I_NEAR] * 15.0 < a.near) | (obs[:, I_YARD] * 10.0 < 3.0)
                    rows = torch.nonzero(near).flatten()
                    if rows.numel():
                        lab = teacher(ad, rows)
                        O.append(obs[rows].clone())
                        S.append(lab["steer"])
                        D.append(lab["dir"] + 1)
                        stats += torch.bincount(lab["plan"].cpu(), minlength=4)[:4].float()
                    far = torch.nonzero(~near & (torch.rand(a.num_envs, device=dev) < a.cheap_frac)).flatten()
                    if far.numel():  # cheap labels: base expert and the scripted gear rule
                        hd = over.inner()  # NB: advances HumanSpeed's state like a normal step would
                        O.append(obs[far].clone())
                        S.append(base[far])
                        D.append(hd[far] + 1)
                act = torch.where(mix, base, st)
                obs = ad.step(act[:, None]).obs
        buf = (buf + [(torch.cat(O), torch.cat(S), torch.cat(D))])[-a.keep:]
        Ob, Sb, Db = (torch.cat([b[i] for b in buf]) for i in range(3))
        ac.train()
        for _ in range(a.epochs):
            for idx in torch.randperm(len(Ob), device=dev).split(16384):
                z = ac.norm(Ob[idx])
                ls = ((ac.actor(z)[:, 0] - Sb[idx]) ** 2).mean()
                ld = nn.functional.cross_entropy(head(z), Db[idx])
                loss = ls + a.dir_coef * ld
                opt.zero_grad()
                loss.backward()
                opt.step()
        log(f"round {r} beta {beta:.2f} labelled {int(sum(len(x) for x in O))} "
            f"(buffer {len(Ob)}), plans chosen {dict(zip(('cont', 'pull', 'minus', 'plus'), stats.tolist()))}, "
            f"mse {ls.item():.4f} ce {ld.item():.3f}, {time.time() - tr:.0f}s")
        save_student(a.out.replace(".pt", f"_r{r}.pt"), ac, head, ck, contract="expert_v4b", teacher="search",
                     base=a.base, round=r)
    save_student(a.out, ac, head, ck, contract="expert_v4b", teacher="search", base=a.base)
    log(f"saved {a.out}")


if __name__ == "__main__":
    main()
