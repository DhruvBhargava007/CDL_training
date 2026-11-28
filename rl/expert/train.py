"""Train the expert: python -m rl.expert.train --env dock --iters 2000 --out data/expert.pt

Deployment expert (rig-conditioned, robust to the human's gear timing):
  python -m rl.expert.train --rigs --speed mix --dagger 30 --iters 1500 --out data/models/expert.pt
--dagger N: warm start by DAgger from the lofisim planner (N rounds) before PPO. The planner is a heuristic
teacher, so PPO is expected to improve on it; the warm start only shortens exploration.
"""
import argparse
import time

import torch

from rl.adapter import make_env
from rl.ppo import PPO, PPOConfig


def dagger(ppo, env, rounds, steps=64, epochs=10, lr=1e-3, keep=6, mb=65536, log=print):
    """Roll out a beta-mixture of planner and policy, label every visited state with the planner's steering,
    regress the actor mean onto the aggregated labels (MSE). Uses true sim state for the labels only."""
    ac, data_o, data_a = ppo.ac, [], []
    opt = torch.optim.Adam(ac.actor.parameters(), lr=lr)
    obs = env.reset()
    for r in range(rounds):
        beta = max(0.0, 1.0 - r / max(1, rounds * 0.6))
        with torch.no_grad():
            for _ in range(steps):
                label = env.planner_expert(obs).clamp(-1, 1)
                act = label if r == 0 else torch.where(torch.rand_like(label) < beta, label, ac.act(obs)[:, 0])
                data_o.append(obs.clone())
                data_a.append(label.clone())
                obs = env.step(act.clamp(-1, 1)[:, None]).obs
        O, A = torch.cat(data_o[-steps * keep:]), torch.cat(data_a[-steps * keep:])  # cap the aggregate
        if ppo.cfg.obs_norm and r < 3:
            ac.norm.update(O)
        for _ in range(epochs):
            for idx in torch.randperm(len(O), device=O.device).split(mb):
                loss = ((ac.actor(ac.norm(O[idx]))[:, 0] - A[idx]) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        log(f"dagger {r} beta {beta:.2f} n {len(O)} mse {loss.item():.4f}")
    ppo.obs = None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", choices=["toy", "dock"], default="dock")
    ap.add_argument("--num-envs", type=int, default=4096)
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--rollout", type=int, default=24)
    ap.add_argument("--minibatches", type=int, default=4)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--randomize", action="store_true")
    ap.add_argument("--rigs", action="store_true", help="53 ft + 28 ft rig mixture, rig params in the obs")
    ap.add_argument("--speed", choices=["human", "skill", "mix"], default="human",
                    help="dock gear model; skill draws a new driver per attempt, so more R/F changes")
    ap.add_argument("--rules", choices=["recover", "terminate"], default="recover")
    ap.add_argument("--mix-skill", type=float, default=0.5, help="--speed mix: share of SkillGear attempts")
    ap.add_argument("--gear", choices=["skill", "stopaware"], default="skill",
                    help="novice gear model for --speed skill/mix (stopaware: rl.expert.gear.StopAwareGear)")
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--init-std", type=float, default=1.0)
    ap.add_argument("--dagger", type=int, default=0, help="DAgger rounds from the planner before PPO")
    ap.add_argument("--bc-coef", type=float, default=0.0, help="planner-imitation regularizer during PPO")
    ap.add_argument("--freeze-norm", action="store_true", help="keep obs normalization fixed (BC resume)")
    ap.add_argument("--target-kl", type=float, default=0.01)
    ap.add_argument("--critic-warmup", type=int, default=0, help="PPO iters with the actor frozen")
    ap.add_argument("--weights", default="", help="reward weight overrides, k=v,k=v")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=0)
    ap.add_argument("--resume")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads or 16)  # CPU parts only; the env and PPO run on --device
    w = {k: float(v) for k, v in (kv.split("=") for kv in a.weights.split(",") if kv)}
    kw = {"randomize": a.randomize, "speed": a.speed, "rigs": a.rigs, "shaping_gamma": a.gamma, "rules": a.rules,
          **({"mix_skill": a.mix_skill} if a.speed == "mix" else {}), **({"weights": w} if w else {})} \
        if a.env == "dock" else {}
    def build(n, seed):
        e = make_env(a.env, n, a.device, seed, **kw)
        if a.gear == "stopaware" and a.env == "dock":
            from rl.expert.gear import use_stop_aware
            use_stop_aware(e, seed)
        return e
    env = build(a.num_envs, a.seed)
    ppo = PPO(env, PPOConfig(seed=a.seed, rollout=a.rollout, minibatches=a.minibatches, entropy_coef=0.0, gamma=a.gamma, lr=a.lr,
                             init_std=a.init_std, bc_coef=a.bc_coef, target_kl=a.target_kl,
                             norm_update=not (a.dagger or a.freeze_norm)))
    if a.bc_coef > 0:
        ppo.teacher = lambda obs: env.planner_expert(obs).clamp(-1, 1)[:, None]
    meta = {"role": "expert", "env": a.env, "rigs": a.rigs, "speed": a.speed, "dagger": a.dagger, "rules": a.rules,
            "bc_coef": a.bc_coef, "gear": a.gear, "mix_skill": a.mix_skill, "resume": a.resume or "",
            "rig_obs": bool(getattr(env, "rig_obs", False))}
    if a.resume:
        ppo.load(a.resume)
        ppo.lr = a.lr  # the command line wins over the checkpoint's adaptive lr
        for g in ppo.opt.param_groups:
            g["lr"] = a.lr
    t0 = time.time()
    if a.dagger:
        denv = build(min(a.num_envs, 8192), a.seed + 7)
        dagger(ppo, denv, a.dagger, log=lambda m: print(f"[{time.time() - t0:.0f}s] {m}", flush=True))
        ppo.save(a.out.replace(".pt", "_bc.pt"), **meta)
        del denv
    hist = []
    log_every = max(1, a.iters // 50)
    for i in range(a.iters):
        h = ppo.iterate(train_actor=i >= a.critic_warmup)
        hist.append(h)
        if ppo.iteration % log_every == 0:
            print(f"[{time.time() - t0:.0f}s]", ppo.iteration, {k: round(v, 5) for k, v in h.items()}, flush=True)
        if a.save_every and ppo.iteration % a.save_every == 0:
            ppo.save(a.out.replace(".pt", f"_{ppo.iteration}.pt"), **meta)
    ppo.save(a.out, **meta)
    return hist


if __name__ == "__main__":
    main()
