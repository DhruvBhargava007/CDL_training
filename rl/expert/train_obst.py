"""Obstacle-aware expert (expert_v4): expert_v3_1 widened with lofisim.rays features, trained by DAgger onto a
shielded teacher. Reuses rl.expert.train_slots (widen, dagger) and rl.expert.multi_env (MultiAdapter) by import.

    uv run --no-sync python -m rl.expert.train_obst --resume data/models/expert_v3_1.pt \
        --out data/models/expert_v4.pt --device mps --num-envs 16384 --pool 4096 --dagger 20
    uv run --no-sync python -m rl.expert.train_obst --export data/models/expert_v4.pt --ts data/models/deploy/expert_v4.ts

Observation (48): the 32 expert_v3 keys (EXPERT_KEYS + lofisim.multi.LAYOUT_OBS) followed by lofisim.rays.RAY_KEYS
(12 body-relative clearance rays to obstacles / the yard line, the nearest obstacle point in the box frame, its
side and distance). Warm start: train_slots.widen copies v3_1's weights for the first 32 inputs and starts the 16
new inputs at zero weight, so v4 == v3_1 at initialization.

Teacher (privileged, it simulates the obstacles): v3_1's steering, shielded. Where an obstacle is near (nearest
obstacle < shield_near m), candidate steering commands (v3_1's action and offsets of it) are rolled out
`horizon` s with the rig's kinematics at the commanded direction of travel; the label is v3_1's action if its
predicted minimum obstacle clearance stays >= shield_gap, else the candidate with the best score
min(clearance, shield_gap) * w - |candidate - v3_1 action| (keep away from the obstacle, change the docking as
little as possible). The student learns to do this from what it observes (the rays).

Layouts: lofisim.multi_obst.obstacle_specs (LayoutDist + obstacles beside the box mouth + random yard objects),
tight yards oversampled (--p-tight 0.4), set-up pose noise +-1 m / +-6 deg yaw / +-8 deg hitch (--start-noise,
the deploy tracker's handoff errors).
"""
import argparse
import json
import time

import torch

from lofisim import kinematics as K
from lofisim import scenario as S
from lofisim.multi import LayoutPool
from lofisim.rays import RAY_KEYS, canonical_box_frame, ray_features
from rl.expert.multi_env import MultiAdapter
from rl.expert.train_slots import dagger, v3_keys, widen

N_V3 = 32


def v4_keys():
    return v3_keys() + list(RAY_KEYS)


class ObstAdapter(MultiAdapter):
    """MultiAdapter whose observation also carries lofisim.rays features (48 columns). steer_delay=(lo, hi) s: an
    extra command-to-steering lag per env, uniform in [lo, hi] (whole control steps), redrawn every attempt (the
    deploy loop lags lofisim by ~0.5 s: rl.expert.eval_slots.DEPLOY_STEER_DELAY)."""

    def __init__(self, *a, steer_delay=None, **kw):
        super().__init__(*a, **kw)
        self.obs_dim = N_V3 + len(RAY_KEYS)
        self.delay_range = steer_delay
        self.kmax = 0 if not steer_delay else round(steer_delay[1] / self.dt)
        B = self.num_envs
        self.k = torch.zeros(B, dtype=torch.long, device=self.device)
        self.dq = torch.zeros(B, self.kmax + 1, device=self.device)
        self.fresh_q = torch.ones(B, dtype=torch.bool, device=self.device)
        if steer_delay:
            self._draw_delay(torch.ones(B, dtype=torch.bool, device=self.device))

    def _draw_delay(self, m):
        lo, hi = (round(v / self.dt) for v in self.delay_range)
        k = torch.randint(lo, hi + 1, (self.num_envs,), device=self.device, generator=self.gen)
        self.k = torch.where(m, k, self.k)
        self.fresh_q = self.fresh_q | m

    def reset(self, mask=None):
        out = super().reset(mask)
        if self.kmax:
            self._draw_delay(torch.ones(self.num_envs, dtype=torch.bool, device=self.device) if mask is None
                             else mask)
        return out

    def step(self, action):
        if not self.kmax:
            return super().step(action)
        a = action.reshape(self.num_envs, -1)[:, 0]
        q = torch.cat([a[:, None], self.dq[:, :-1]], 1)
        q = torch.where(self.fresh_q[:, None], a[:, None].expand_as(q), q)  # a new attempt: no stale commands
        self.dq, self.fresh_q = q, torch.zeros_like(self.fresh_q)
        applied = q.gather(1, self.k[:, None])
        s = super().step(applied)
        done = s.terminated | s.truncated
        if bool(done.any()):
            self._draw_delay(done)
        return s

    def rays(self, state=None, params=None):
        e = self.env
        st = e.state if state is None else state
        p = e.params if params is None else params
        return ray_features(e.sc.rects(st, p), e.rects_obst, e.circ_obst, e.poly, canonical_box_frame)

    def _cat(self, obs, params=None):
        base = super()._cat(obs, params)
        return torch.cat([base, self.rays(params=params)], -1)


def shield_teacher(f32, ad, horizon=2.5, dt=0.1, gap=0.5, near=6.0, w=10.0,
                   offsets=(-1.0, -0.6, -0.3, 0.3, 0.6, 1.0)):
    """Teacher obs (B, 48) -> (B,): f32 (expert_v3_1) shielded against predicted obstacle contact (module doc)."""
    def teach(obs):
        a = f32(obs[:, :N_V3]).reshape(-1).clamp(-1, 1)
        e = ad.env
        if not (e.rects_obst.shape[1] or e.circ_obst.shape[1]):
            return a
        nd = obs[:, N_V3 + RAY_KEYS.index("near_dist")] * 15.0
        idx = torch.nonzero(nd < near).flatten()
        if idx.numel() == 0:
            return a
        cands = torch.stack([a[idx]] + [(a[idx] + o).clamp(-1, 1) for o in offsets], 1)  # (n, C)
        n, C = cands.shape
        st = e.state[idx].repeat_interleave(C, 0)
        p = K.Params(**{f: getattr(e.params, f)[idx].repeat_interleave(C) for f in e.params.__dataclass_fields__})
        want = e.want[idx].repeat_interleave(C)
        want = torch.where(want == 0, e.gear[idx].repeat_interleave(C), want)
        vt = torch.where(want > 0, p.creep_fwd, torch.where(want < 0, -p.creep_rev, torch.zeros_like(p.creep_rev)))
        cmd = cands.reshape(-1)
        sc = e.sc
        ro, rc = e.rects_obst[idx].repeat_interleave(C, 0), e.circ_obst[idx].repeat_interleave(C, 0)
        saved = (sc.obstacle_rects, sc.obstacle_circles)
        sc.obstacle_rects, sc.obstacle_circles = ro, rc
        try:
            mn = torch.full((n * C,), float("inf"), device=obs.device)
            for _ in range(int(horizon / dt)):
                st = K.advance(st, vt, cmd, p, dt)
                mn = torch.minimum(mn, S.obstacle_clearance(sc, sc.rects(st, p)))
        finally:
            sc.obstacle_rects, sc.obstacle_circles = saved
        mn = mn.reshape(n, C)
        score = mn.clamp(max=gap) * w - (cands - a[idx, None]).abs()
        best = cands.gather(1, score.argmax(1, keepdim=True))[:, 0]
        keep = mn[:, 0] >= gap
        out = a.clone()
        out[idx] = torch.where(keep, a[idx], best)
        return out
    return teach


def export_v4(ckpt, out):
    from rl.export import _Policy
    from rl.ppo import load_policy
    ac, meta = load_policy(ckpt, "cpu")
    keys = v4_keys()
    if ac.norm.mean.numel() != len(keys):
        raise ValueError(f"obs dim {ac.norm.mean.numel()} != {len(keys)} keys")
    m = torch.jit.script(_Policy(ac.norm.mean, ac.norm.var, ac.norm.clip, ac.actor, "expert").eval())
    spec = {"kind": "expert", "keys": keys, "source": str(ckpt), "meta": meta, "contract": "expert_v4"}
    torch.jit.save(m, out, _extra_files={"spec.json": json.dumps(spec)})
    return spec


@torch.no_grad()
def evaluate(policy, ad, n_rep=1):
    """Success, contact rate and pull-ups over every pool layout (policy: obs (B, 48) -> (B,))."""
    from rl.expert.evaluate import run_episodes
    P, B = ad.pool.n, ad.num_envs
    succ = cont = pulls = n = 0.0
    contact = torch.zeros(B, dtype=torch.bool, device=ad.device)
    inner = ad.step

    def step(action):
        s = inner(action)
        e = ad.env
        contact.logical_or_(e.obstacle_clearance(e.sc.rects(e.state, e.params)) <= 0)
        return s
    ad.step = step
    try:
        for start in range(0, P * n_rep, B):
            idx = torch.arange(start, start + B, device=ad.device) % P
            ad.env.set_layouts(idx)
            contact.zero_()
            o = run_episodes(ad, lambda adapter, obs: policy(obs))
            succ += float(o["success"].float().sum())
            cont += float(contact.float().sum())
            pulls += float(o["pullups"].float().sum())
            n += B
    finally:
        ad.step = inner
        ad.env.set_layouts(None)
        ad.env.auto_reset = True
    return {"success": succ / n, "contact": cont / n, "pullups": pulls / n, "n": int(n)}


def council_bluffs_spec(path="scenarios/alley_dock_v1_vnl56_map_council_bluffs_whs.yaml"):
    """The Council Bluffs map scenario (obstacles pruned to the yard) with the fitted set-up pose
    (lofisim.slots.fit_setup_pose), canonical frame; None if the file is missing."""
    from pathlib import Path

    import yaml

    from lofisim.slots import canonical_spec, fit_setup_pose
    from rl.expert.multi_env import prune_obstacles
    p = Path(path)
    if not p.exists():
        return None
    spec = prune_obstacles(yaml.safe_load(p.read_text()))
    pose, _ = fit_setup_pose(spec)
    spec["start"] = {"tractor_rear_axle": [float(pose[0]), float(pose[1])], "tractor_yaw": float(pose[2]),
                     "hitch": float(pose[3]) if len(pose) > 3 else 0.0}
    return canonical_spec(spec)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", default="data/models/expert_v3_1.pt")
    ap.add_argument("--teacher", default="data/models/deploy/expert_v3_1.ts")
    ap.add_argument("--out", default="data/models/expert_v4.pt")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--num-envs", type=int, default=16384)
    ap.add_argument("--pool", type=int, default=4096)
    ap.add_argument("--pool-seed", type=int, default=11)
    ap.add_argument("--p-obst", type=float, default=0.8)
    ap.add_argument("--max-obstacles", type=int, default=24)
    ap.add_argument("--p-tight", type=float, default=0.4, help="share of tight yards (LayoutDist.p_tight, 0.15)")
    ap.add_argument("--start-noise", type=float, nargs=3, default=(1.0, 0.105, 0.14),
                    help="set-up pose noise half-widths: m, yaw rad, hitch rad (deploy handoff errors: 0.35 m, "
                         "1.5-6 deg yaw, 2.5-7.5 deg hitch)")
    ap.add_argument("--dagger", type=int, default=20)
    ap.add_argument("--dagger-lr", type=float, default=1e-4)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--eval", type=int, default=0, help="evaluate on this many held-out layouts (seed 777) and exit")
    ap.add_argument("--expert", help="--eval: .pt/.ts to evaluate (48 keys, or 32 keys = v3)")
    ap.add_argument("--cases", nargs="*", help="--eval: subset of no_obstacles obstacles tight_noisy "
                                               "council_bluffs_noisy")
    ap.add_argument("--export")
    ap.add_argument("--ts")
    a = ap.parse_args(argv)
    if a.export:
        print(json.dumps(export_v4(a.export, a.ts)["keys"]))
        return None
    torch.set_num_threads(a.threads)
    from lofisim.multi_obst import obstacle_specs
    from rl.expert.gear import use_stop_aware
    from rl.export import load_expert_batched
    t0 = time.time()

    def log(m):
        print(f"[{time.time() - t0:.0f}s] {m}", flush=True)
    if a.eval:
        from lofisim.slots import LayoutDist
        f = load_expert_batched(a.expert, a.device)
        n_in = 48
        if str(a.expert).endswith(".ts"):
            extra = {"spec.json": ""}
            torch.jit.load(a.expert, map_location="cpu", _extra_files=extra)
            n_in = len(json.loads(extra["spec.json"])["keys"])
        pol = f if n_in == 48 else (lambda obs, f=f: f(obs[:, :N_V3]))
        noise = (0.4, 0.105, 0.14)  # deploy handoff errors (coordinator, Council Bluffs diagnosis)
        cases = {"no_obstacles": (obstacle_specs(a.eval, 777, p_obst=0.0), None),
                 "obstacles": (obstacle_specs(a.eval, 777, p_obst=1.0), None),
                 "tight_noisy": (obstacle_specs(a.eval // 2, 778, dist=LayoutDist(p_tight=1.0), p_obst=0.5), noise)}
        cb = council_bluffs_spec()
        if cb is not None:
            cases["council_bluffs_noisy"] = ([cb] * max(a.eval // 4, 64), noise)
        out = {}
        for name, (specs, nz) in cases.items():
            if a.cases and name not in a.cases:
                continue
            pool = LayoutPool(specs, a.device, a.max_obstacles)
            kw = {"start_noise": nz} if nz else {}
            ad = ObstAdapter(min(a.num_envs, pool.n), pool, device=a.device, seed=a.seed, speed="mix", **kw)
            use_stop_aware(ad, a.seed)
            out[name] = evaluate(pol, ad)
            log(f"{a.expert} {name}: {out[name]}")
        print(json.dumps(out))
        return out
    from lofisim.slots import LayoutDist
    specs = obstacle_specs(a.pool, a.pool_seed, dist=LayoutDist(p_tight=a.p_tight), p_obst=a.p_obst)
    pool = LayoutPool(specs, a.device, a.max_obstacles)
    log(f"pool {pool.n} layouts")
    ad = ObstAdapter(a.num_envs, pool, device=a.device, seed=a.seed, speed="mix",
                     start_noise=tuple(a.start_noise))
    use_stop_aware(ad, a.seed)
    ad.set_mix(0.05)
    from rl.ppo import PPO, PPOConfig
    ck = torch.load(a.resume, map_location="cpu", weights_only=True)
    ppo = PPO(ad, PPOConfig(**{**ck["cfg"], "seed": a.seed, "norm_update": False}))
    widen(ppo, a.resume, ad)
    log(f"widened {a.resume} to {ad.obs_dim} inputs")
    f32 = load_expert_batched(a.teacher, a.device)
    teacher = shield_teacher(f32, ad)
    meta = {"role": "expert", "env": "slots+obstacles", "rigs": True, "rig_obs": True, "speed": "mix",
            "gear": "stopaware", "rules": "recover", "resume": a.resume, "teacher": f"shield({a.teacher})",
            "pool": a.pool, "pool_seed": a.pool_seed, "obs_keys": "EXPERT_KEYS+LAYOUT_OBS+RAY_KEYS",
            "contract": "expert_v4"}

    def lg(m):
        log(m)
        if m.startswith("dagger "):
            r = int(m.split()[1])
            ppo.save(a.out.replace(".pt", f"_d{r}.pt"), **meta)
    dagger(ppo, ad, teacher, a.dagger, steps=a.steps, lr=a.dagger_lr, log=lg)
    ppo.save(a.out, **meta)
    log(f"saved {a.out}")
    return None


if __name__ == "__main__":
    main()
