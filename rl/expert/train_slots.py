"""Train the slot-general expert (expert_v3): PPO on lofisim.multi.MultiDockEnv, one random slot layout per env.

    uv run python -m rl.expert.train_slots --resume data/models/expert_v2.pt --out data/models/expert_v3.pt \
        --device mps --num-envs 16384 --iters 1500 --save-every 50
    uv run python -m rl.expert.train_slots --export data/models/expert_v3.pt --ts data/models/deploy/expert_v3.ts

expert_v3 RECIPE (what was shipped, 2026-11-30): expert_v3.pt = expert_v3a_dagger.pt, i.e. the widened v2 after 24
DAgger rounds onto the mirror-symmetrized, virtual-cone v2 teacher (below), no PPO:
    uv run python -m rl.expert.train_slots --resume data/models/expert_v2.pt --out data/models/expert_v3a.pt \
        --num-envs 16384 --pool 8192 --dagger 24 --lr 3e-5 --target-kl 0 --iters 0 [--setup-R 17 25] ...
PPO fine-tuning after it (v3a: lr 3e-5, critic warm-up 10; v3b: lr 2e-5, warm-up 150, --anchor on the DAgger
student with --bc-coef 0.2, map scenarios in the pool) LOWERED held-out success (0.92 -> 0.71 for v3b) while the
training-time success EMA stayed ~0.8; cause not found yet (suspects: v2's critic on the widened observation,
prioritized layout replay, policy std 0.13 vs KL). Kept for reference: data/models/expert_v3{a,b}_*.pt.

expert_v3_1 RECIPE (2026-12-01): expert_v3_1.pt = expert_v31s_dagger.pt: 30 DAgger rounds (lr 1e-4) from
expert_v3 onto selected_teacher (the frozen expert_v3 where it docks in simulation, mirrored v2 on the 19 of 8289
layouts only v2 docks), layouts with the default set-up rule, no PPO:
    uv run python -m rl.expert.train_slots --resume data/models/expert_v3.pt --out data/models/expert_v31s.pt \
        --num-envs 16384 --pool 8192 --pool-seed 4 --default-setup --iters 0 --dagger 30 --dagger-lr 1e-4 \
        --select-teacher data/models/deploy/expert_v3.ts
Filtered self-imitation (--expit: clone the successful attempts with few pull-ups of noisy rollouts) made things
worse: success with deterministic actions went 0.893 -> 0.865 -> 0.854 and with noise 0.15 went 0.87 -> 0.59 over
3 rounds (data/runs/expert_v3/train_v31_expit.log). Only successful states were kept, so the policy lost the
recovery coverage that DAgger's off-policy labels give and became brittle to perturbations. Most of the gain on
angled slots and tight yards came from the set-up rule (lofisim.slots default_lead_in / default_R).

Warm start: a 25-key checkpoint (expert_v2.pt) is widened to the 32-key observation: its weights are copied for
the first 25 inputs, the 7 new inputs start with zero weights (so the initial policy is exactly v2), and the
normalizer keeps v2's statistics for the old inputs and gets the new inputs' statistics from a rollout over the
layout distribution; it is then frozen (as in the v2 recipe).

--dagger N: before PPO, N DAgger rounds onto the mirror-symmetrized teacher (default expert_v2.ts): v2 on
driver-side layouts, -v2(mirror(obs)) on blind-side ones (the problem is mirror symmetric), so PPO starts from
v2-level behaviour on both sides instead of v2's 0.17 on the blind side.

Curriculum: share of attempts on the trained layout (pool layout 0) goes linearly from --p-orig0 to --p-orig1
over --ramp iterations; the remaining attempts draw random layouts, a fraction --prio of them in proportion to
each layout's recent failure rate (prioritized level replay; EMA of per-layout success), the rest uniformly.
"""
import argparse
import json
import time

import torch

from rl.expert.multi_env import V3_KEYS_EXTRA, MultiAdapter, make_pool
from rl.ppo import PPO, PPOConfig

V3_KEYS = None  # filled lazily (needs rl.export)


def v3_keys():
    from rl.export import EXPERT_KEYS
    return list(EXPERT_KEYS) + list(V3_KEYS_EXTRA)


def widen(ppo, ckpt, env, n_steps=300, every=3):
    """Load a 25-key checkpoint into a 32-key PPO (zero weights for the new inputs; see module doc). The new
    inputs' statistics come from a rollout of the widened (= old) policy, every `every`-th step; their variance
    is floored at 0.01 (the features are scaled to about [0, 1]) so rare values do not blow up after norming."""
    k = torch.load(ckpt, map_location=ppo.device, weights_only=True)
    old = k["model"]
    n_old = k["obs_dim"]
    sd = ppo.ac.state_dict()
    for name, v in old.items():
        if name.startswith("norm."):
            continue
        if v.shape == sd[name].shape:
            sd[name] = v.clone()
        elif v.dim() == 2 and v.shape[0] == sd[name].shape[0] and v.shape[1] == n_old:
            w = torch.zeros_like(sd[name])
            w[:, :n_old] = v
            sd[name] = w
        else:
            raise ValueError(f"cannot widen {name}: {tuple(v.shape)} -> {tuple(sd[name].shape)}")
    # normalizer: old stats for the old inputs, rollout stats for the new ones
    sd["norm.mean"][:n_old], sd["norm.var"][:n_old], sd["norm.count"] = old["norm.mean"], old["norm.var"], \
        old["norm.count"]
    ppo.ac.load_state_dict(sd)
    obs, rows = env.reset(), []
    with torch.no_grad():
        for t in range(n_steps):
            if t % every == 0:
                rows.append(obs[:, n_old:].clone())
            obs = env.step(ppo.ac.act(obs).clamp(-1, 1)).obs
    X = torch.cat(rows)
    ppo.ac.norm.mean[n_old:] = X.mean(0)
    ppo.ac.norm.var[n_old:] = X.var(0, unbiased=False).clamp(min=1e-2)
    env.reset()
    ppo.obs = None


MIRROR = torch.tensor([-1, 1, -1, 1, -1, 1, -1, 1, -1, 1, 1, -1, 1, -1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
                      dtype=torch.float32)  # sign flips of the 25 EXPERT_KEYS under the u -> -u mirror


def mirrored_teacher(f25, env):
    """Teacher for blind-side layouts from a driver-side 25-key expert f25: the dynamics, HumanSpeed and the box
    frame are mirror symmetric (u -> -u, angles and steering negated), so on a layout whose set-up pose is on the
    -u side (canonical start x < 0) act as -f25(mirror(obs)). Elsewhere f25(obs)."""
    m = MIRROR.to(env.device)
    from lofisim.multi import cone_clearance_b

    def teach(obs):
        o = obs[:, :25].clone()
        # the 25-key expert only knows cones on the box lines (its clearance input): show it virtual cones at the
        # trained positions (0, D/3, 2D/3, D on both lines) whatever the layout's real cones are
        e = env.env
        w, D = e.width / 2, e.depth
        d = torch.stack([torch.zeros_like(D), D / 3, 2 * D / 3, D], 1)  # (B, 4)
        vc = torch.cat([torch.stack([-w[:, None].expand_as(d), -d], -1), torch.stack([w[:, None].expand_as(d), -d],
                                                                                    -1)], 1)
        clr = cone_clearance_b(e.sc.rects(e.state, e.params), vc, e.pool.cone_radius)
        o[:, 15] = clr.clamp(-1, 5) / 5
        blind = env.env.start_b[:, 0] < 0
        a = f25(o)
        am = -f25(o * m)
        return torch.where(blind, am, a).reshape(-1)
    return teach


def dagger(ppo, env, teacher, rounds, steps=64, epochs=8, lr=5e-4, keep=6, mb=65536, log=print):
    """DAgger onto `teacher` (obs -> (B,)) without touching the normalizer (rl.expert.train.dagger otherwise)."""
    ac, data_o, data_a = ppo.ac, [], []
    opt = torch.optim.Adam(ac.actor.parameters(), lr=lr)
    obs = env.reset()
    for r in range(rounds):
        beta = max(0.0, 1.0 - r / max(1, rounds * 0.5))
        with torch.no_grad():
            for _ in range(steps):
                label = teacher(obs).clamp(-1, 1)
                act = torch.where(torch.rand_like(label) < beta, label, ac.act(obs)[:, 0])
                data_o.append(obs.clone())
                data_a.append(label.clone())
                obs = env.step(act.clamp(-1, 1)[:, None]).obs
        data_o, data_a = data_o[-steps * keep:], data_a[-steps * keep:]
        O, A = torch.cat(data_o), torch.cat(data_a)
        for _ in range(epochs):
            for idx in torch.randperm(len(O), device=O.device).split(mb):
                loss = ((ac.actor(ac.norm(O[idx]))[:, 0] - A[idx]) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        log(f"dagger {r} beta {beta:.2f} n {len(O)} mse {loss.item():.5f}")
    ppo.obs = None


@torch.no_grad()
def rollout_successes(ac, ad, noise, rho=0.9, max_pullups=2, steps=None):
    """One attempt per env with the current actor plus temporally correlated steering noise (std `noise` per env,
    AR(1) with coefficient rho). Returns (obs, act) of the successful attempts with <= max_pullups pull-ups,
    plus per-env (success, layout)."""
    env = ad.env
    env.auto_reset = False
    obs = ad.reset()
    B, dev = ad.num_envs, ad.device
    n = torch.zeros(B, device=dev)
    done = torch.zeros(B, dtype=torch.bool, device=dev)
    succ = torch.zeros_like(done)
    pulls = torch.zeros(B, dtype=torch.long, device=dev)
    O, A, M = [], [], []
    steps = steps or int(env.sc.spec["failure"]["time_limit_s"] / env.dt) + 1
    for _ in range(steps):
        n = rho * n + (1 - rho * rho) ** 0.5 * noise * torch.randn(B, device=dev)
        a = (ac.act(obs)[:, 0] + n).clamp(-1, 1)
        O.append(obs.half())
        A.append(a.half())
        M.append(~done)
        s = ad.step(a[:, None])
        info = ad.last_info
        fin = (s.terminated | s.truncated) & ~done
        succ |= fin & info["success"].bool()
        pulls = torch.where(fin, info["pullups"], pulls)
        done |= fin
        obs = s.obs
        if bool(done.all()):
            break
    keep = succ & (pulls <= max_pullups)
    Mk = torch.stack(M) & keep[None]
    O, A = torch.stack(O)[Mk].float(), torch.stack(A)[Mk].float()
    env.auto_reset = True
    return O, A, succ, env.layout.clone()


def expert_iteration(ppo, ad, rounds, noise=(0.0, 0.15, 0.3), epochs=4, lr=2e-4, mb=65536, keep=2, log=print,
                     on_round=None):
    """Filtered self-imitation: every round, roll out the actor (env groups with each noise level in `noise`;
    0 = the deterministic policy, which anchors what already works), keep the successful attempts with few
    pull-ups and regress the actor mean onto their actions (MSE); data from the last `keep` rounds."""
    ac = ppo.ac
    opt = torch.optim.Adam(ac.actor.parameters(), lr=lr)
    B = ad.num_envs
    sig = torch.tensor(noise, device=ad.device).repeat_interleave(-(-B // len(noise)))[:B]
    buf = []
    for r in range(rounds):
        O, A, succ, _ = rollout_successes(ac, ad, sig)
        rates = [float(succ[sig == v].float().mean()) for v in noise]
        buf = (buf + [(O, A)])[-keep:]
        Ob, Ab = torch.cat([b[0] for b in buf]), torch.cat([b[1] for b in buf])
        for _ in range(epochs):
            for idx in torch.randperm(len(Ob), device=Ob.device).split(mb):
                loss = ((ac.actor(ac.norm(Ob[idx]))[:, 0] - Ab[idx]) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        log(f"expit {r}: success by noise {dict(zip(noise, [round(x, 3) for x in rates]))}, samples {len(O)} "
            f"(buffer {len(Ob)}), mse {loss.item():.5f}")
        if on_round:
            on_round(r)
    ppo.obs = None


@torch.no_grad()
def layout_success(policy, ad, n_rep=1):
    """Success rate per pool layout (pool.n,) of policy(obs) -> (B,), one attempt per env, every layout n_rep
    times (layouts assigned round-robin)."""
    from rl.expert.evaluate import run_episodes
    P = ad.pool.n
    B = ad.num_envs
    succ, cnt = torch.zeros(P, device=ad.device), torch.zeros(P, device=ad.device)
    for start in range(0, P * n_rep, B):
        idx = (torch.arange(start, start + B, device=ad.device) % P)
        ad.env.set_layouts(idx)
        o = run_episodes(ad, lambda adapter, obs: policy(obs))
        succ.index_add_(0, idx, o["success"].float())
        cnt.index_add_(0, idx, torch.ones(B, device=ad.device))
    ad.env.set_layouts(None)
    ad.env.auto_reset = True
    return succ / cnt.clamp(min=1)


def selected_teacher(student_ts, f25, ad, log=print):
    """Teacher chosen per layout by simulated outcome: the frozen current expert where it docks, else the
    mirror-symmetrized v2 (mirrored_teacher) where that docks instead; layouts both fail keep the expert."""
    from rl.export import load_expert_batched
    fs = load_expert_batched(student_ts, ad.device)
    ft = mirrored_teacher(f25, ad)
    s_st = layout_success(lambda o: fs(o), ad)
    s_te = layout_success(ft, ad)
    use_t = (s_st < 0.5) & (s_te > 0.5)
    log(f"teacher selection: expert docks {float(s_st.mean()):.3f}, mirrored v2 {float(s_te.mean()):.3f}, "
        f"v2 teaches {int(use_t.sum())} of {ad.pool.n} layouts")

    def teach(obs):
        return torch.where(use_t[ad.env.layout], ft(obs), fs(obs))
    return teach


class LayoutStats:
    """EMA success per pool layout from finished attempts (wraps adapter.step)."""

    def __init__(self, ad, ema=0.3):
        self.ad, self.ema = ad, ema
        n = ad.pool.n
        self.succ = torch.full((n,), 0.5, device=ad.device)
        self.cnt = torch.zeros(n, device=ad.device)
        self.win_s = torch.zeros(n, device=ad.device)
        self.win_n = torch.zeros(n, device=ad.device)
        inner = ad.step

        def step(action):
            s = inner(action)
            info = ad.last_info
            done = (s.terminated | s.truncated).float()
            lay = info["layout"]
            self.win_n.index_add_(0, lay, done)
            self.win_s.index_add_(0, lay, done * info["success"].float())
            return s
        ad.step = step

    def flush(self):
        """Fold the window into the EMA; returns (episodes, successes, on layout 0 (n, s))."""
        seen = self.win_n > 0
        rate = self.win_s / self.win_n.clamp(min=1)
        a = 1 - (1 - self.ema) ** self.win_n  # more episodes -> bigger step
        self.succ = torch.where(seen, (1 - a) * self.succ + a * rate, self.succ)
        self.cnt += self.win_n
        out = (float(self.win_n.sum()), float(self.win_s.sum()), float(self.win_n[0]), float(self.win_s[0]))
        self.win_n.zero_()
        self.win_s.zero_()
        return out


def export_v3(ckpt, out):
    """TorchScript export with the 32-key contract (rl.export.Expert loads it; keys in spec.json)."""
    from rl.export import _Policy
    from rl.ppo import load_policy
    ac, meta = load_policy(ckpt, "cpu")
    keys = v3_keys()
    if ac.norm.mean.numel() != len(keys):
        raise ValueError(f"obs dim {ac.norm.mean.numel()} != {len(keys)} keys")
    m = torch.jit.script(_Policy(ac.norm.mean, ac.norm.var, ac.norm.clip, ac.actor, "expert").eval())
    spec = {"kind": "expert", "keys": keys, "source": str(ckpt), "meta": meta, "contract": "expert_v3"}
    torch.jit.save(m, out, _extra_files={"spec.json": json.dumps(spec)})
    return spec


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--resume", help="25-key (widened) or 32-key checkpoint")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--num-envs", type=int, default=16384)
    ap.add_argument("--pool", type=int, default=8192)
    ap.add_argument("--pool-seed", type=int, default=1)
    ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--rollout", type=int, default=24)
    ap.add_argument("--minibatches", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--target-kl", type=float, default=0.01)
    ap.add_argument("--gamma", type=float, default=0.999)
    ap.add_argument("--bc-coef", type=float, default=0.0)
    ap.add_argument("--speed", default="mix")
    ap.add_argument("--gear", default="stopaware")
    ap.add_argument("--p-orig0", type=float, default=0.5)
    ap.add_argument("--p-orig1", type=float, default=0.15)
    ap.add_argument("--ramp", type=int, default=300)
    ap.add_argument("--prio", type=float, default=0.5)
    ap.add_argument("--critic-warmup", type=int, default=10)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--maps", type=int, default=48, help="copies of each map-derived scenario in the pool")
    ap.add_argument("--max-obstacles", type=int, default=24, help="obstacles kept per layout (nearest)")
    ap.add_argument("--anchor", help="checkpoint whose actor is the --bc-coef target (instead of the planner)")
    ap.add_argument("--setup-R", type=float, nargs=2, default=(14.0, 25.0),
                    help="set-up arc radius range of the training layouts (randomized handoff pose)")
    ap.add_argument("--default-setup", action="store_true", help="layouts use the default set-up rule "
                    "(lofisim.slots default_R / default_lead_in) instead of --setup-R / --setup-lead")
    ap.add_argument("--setup-lead", type=float, nargs=2, default=(-0.2, 6.0), help="set-up lead-in range (m)")
    ap.add_argument("--dagger", type=int, default=0, help="DAgger rounds onto the mirror-symmetrized --teacher")
    ap.add_argument("--teacher", default="data/models/deploy/expert_v2.ts")
    ap.add_argument("--expit", type=int, default=0, help="rounds of filtered self-imitation (expert iteration)")
    ap.add_argument("--expit-noise", type=float, nargs="+", default=(0.0, 0.15, 0.3))
    ap.add_argument("--expit-lr", type=float, default=2e-4)
    ap.add_argument("--hard-weight", type=float, default=3.0,
                    help="layout draw weight of angled / tight-yard layouts relative to the rest (expit)")
    ap.add_argument("--select-teacher", help="exported current expert (.ts): DAgger teacher = it, or mirrored v2 "
                                              "on the layouts only v2 docks (selected_teacher)")
    ap.add_argument("--dagger-lr", type=float, default=5e-4)
    ap.add_argument("--export", help="checkpoint to export (with --ts) and exit")
    ap.add_argument("--ts")
    a = ap.parse_args(argv)
    if a.export:
        print(json.dumps(export_v3(a.export, a.ts)["keys"]))
        return
    torch.set_num_threads(a.threads)
    t0 = time.time()
    from lofisim.slots import LayoutDist
    dist = LayoutDist() if a.default_setup else LayoutDist(R=tuple(a.setup_R), lead_in=tuple(a.setup_lead))
    pool = make_pool(a.pool, a.pool_seed, a.device, dist=dist, maps=a.maps, max_obstacles=a.max_obstacles)
    print(f"[{time.time() - t0:.0f}s] pool {pool.n} layouts on {a.device}", flush=True)
    ad = MultiAdapter(a.num_envs, pool, device=a.device, seed=a.seed, speed=a.speed, shaping_gamma=a.gamma)
    if a.gear == "stopaware":
        from rl.expert.gear import use_stop_aware
        use_stop_aware(ad, a.seed)
    ad.set_mix(a.p_orig0)
    stats = LayoutStats(ad)
    ppo = PPO(ad, PPOConfig(seed=a.seed, rollout=a.rollout, minibatches=a.minibatches, entropy_coef=0.0,
                            gamma=a.gamma, lr=a.lr, bc_coef=a.bc_coef, target_kl=a.target_kl, norm_update=False))
    if a.bc_coef > 0 and a.anchor:
        from rl.ppo import load_policy
        anc, _ = load_policy(a.anchor, a.device)
        ppo.teacher = lambda obs: anc.act(obs).clamp(-1, 1)
    elif a.bc_coef > 0:
        ppo.teacher = lambda obs: ad.planner_expert(obs).clamp(-1, 1)[:, None]
    meta = {"role": "expert", "env": "slots", "rigs": True, "rig_obs": True, "speed": a.speed, "gear": a.gear,
            "rules": "recover", "resume": a.resume or "", "pool": a.pool, "pool_seed": a.pool_seed,
            "obs_keys": "EXPERT_KEYS+LAYOUT_OBS", "contract": "expert_v3", "setup_R": list(a.setup_R),
            "setup_lead": list(a.setup_lead), "maps": a.maps, "anchor": a.anchor or "", "bc_coef": a.bc_coef}
    if a.resume:
        k = torch.load(a.resume, map_location="cpu", weights_only=True)
        if k["obs_dim"] == ad.obs_dim:
            ppo.load(a.resume)
            ppo.lr = a.lr
            for g in ppo.opt.param_groups:
                g["lr"] = a.lr
        else:
            widen(ppo, a.resume, ad)
            ppo.iteration = k["iteration"]
        print(f"[{time.time() - t0:.0f}s] resumed {a.resume} at iteration {ppo.iteration}", flush=True)
    if a.dagger:
        from rl.export import load_expert_batched
        f25 = load_expert_batched(a.teacher, a.device)
        ad.set_mix(0.1)
        lg = lambda m: print(f"[{time.time() - t0:.0f}s] {m}", flush=True)
        teacher = selected_teacher(a.select_teacher, f25, ad, lg) if a.select_teacher else mirrored_teacher(f25, ad)
        dagger(ppo, ad, teacher, a.dagger, lr=a.dagger_lr, log=lg)
        ppo.save(a.out.replace(".pt", "_dagger.pt"), **meta)
        ad.reset()
    if a.expit:
        hard = torch.tensor([1.0] + [a.hard_weight if ((sp.get("layout") or {}).get("angle_deg", 90.0) < 89.9
                                                        or (sp.get("layout") or {}).get("front_room", 99) < 13)
                                     else 1.0 for sp in pool.specs[1:]], device=ad.device)
        hard[0] = 0.05 * hard[1:].sum()  # the original layout: ~5% of draws
        ad.env.layout_weights = hard

        def save_round(r):
            ppo.save(a.out.replace(".pt", f"_expit{r}.pt"), **meta, expit_round=r)
        expert_iteration(ppo, ad, a.expit, tuple(a.expit_noise), lr=a.expit_lr,
                         log=lambda m: print(f"[{time.time() - t0:.0f}s] {m}", flush=True), on_round=save_round)
        ad.set_mix(a.p_orig0)
    start_it = ppo.iteration
    for i in range(a.iters):
        frac = min(1.0, i / max(1, a.ramp))
        p_orig = a.p_orig0 + (a.p_orig1 - a.p_orig0) * frac
        fail = (1 - stats.succ[1:]).clamp(min=0.02)
        w = (1 - a.prio) / (pool.n - 1) + a.prio * fail / fail.sum()
        ad.set_mix(p_orig, w)
        h = ppo.iterate(train_actor=i >= a.critic_warmup)
        if ppo.iteration % a.log_every == 0:
            n, s, n0, s0 = stats.flush()
            seen = stats.cnt[1:] > 0
            h |= {"succ": s / max(n, 1), "succ_orig": s0 / max(n0, 1), "eps": n, "p_orig": p_orig,
                  "layout_succ_ema": float(stats.succ[1:][seen].mean()) if bool(seen.any()) else 0.0,
                  "layouts_seen": int(seen.sum())}
            el = time.time() - t0
            print(f"[{el:.0f}s] it {ppo.iteration}", {k: round(v, 4) if isinstance(v, float) else v
                                                     for k, v in h.items()}, flush=True)
        if a.save_every and (ppo.iteration - start_it) % a.save_every == 0:
            ppo.save(a.out.replace(".pt", f"_{ppo.iteration}.pt"), **meta)
            torch.save(stats.succ.cpu(), a.out.replace(".pt", "_layout_succ.pt"))
    ppo.save(a.out, **meta)
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
