"""Train the coach: python -m rl.coach.train --env dock --expert data/expert.pt --iters 2000 --out data/coach.pt

--expert is a checkpoint from rl.expert.train, or "scripted" (toy rule / lofisim planner; stand-in only).
"""
import argparse
import time

import torch

from rl.adapter import make_env
from rl.coach.env import CoachEnv
from rl.ppo import PPO, PPOConfig, load_policy


def expert_fn(spec, kind, env, device):
    if spec == "scripted":
        if kind == "toy":
            from rl.toy import toy_expert
            return toy_expert
        return env.planner_expert
    ac, meta = load_policy(spec, device)
    if meta.get("role") != "expert" or meta.get("env") != kind:
        raise ValueError(f"{spec} is not an expert checkpoint for env {kind}")
    if hasattr(ac.norm, "mean") and ac.norm.mean.numel() != env.obs_dim:
        raise ValueError(f"{spec} expects obs dim {ac.norm.mean.numel()}, env has {env.obs_dim} (--rigs?)")
    return lambda obs: ac.act(obs)[:, 0].clamp(-1, 1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", choices=["toy", "dock"], default="dock")
    ap.add_argument("--expert", required=True)
    ap.add_argument("--num-envs", type=int, default=4096)
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--rollout", type=int, default=24)
    ap.add_argument("--max-steps", type=int, default=3000)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--randomize", action="store_true")
    ap.add_argument("--rigs", action="store_true", help="53 ft + 28 ft rig mixture, rig params in the obs")
    ap.add_argument("--speed", choices=["human", "skill", "mix"], default="human", help="dock gear model")
    ap.add_argument("--minibatches", type=int, default=4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--rules", choices=["recover", "terminate"], default="recover")
    ap.add_argument("--entropy", type=float, default=0.1, help="paper Table 1: 0.1")
    ap.add_argument("--log-std-max", type=float, default=0.7, help="cap on the policy noise (log std)")
    ap.add_argument("--init-std", type=float, default=1.0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=0)
    ap.add_argument("--success-on", choices=["executed", "learner_proxy"], default="executed")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads or 16)  # CPU parts only
    kw = {"randomize": a.randomize, "reset_to": "checkpoint", "speed": a.speed, "rigs": a.rigs,
          "rules": a.rules} \
        if a.env == "dock" else {}
    base = make_env(a.env, a.num_envs, a.device, a.seed, **kw)
    env = CoachEnv(base, expert_fn(a.expert, a.env, base, a.device), max_steps=a.max_steps, seed=a.seed,
                   success_on=a.success_on)
    ppo = PPO(env, PPOConfig(seed=a.seed, rollout=a.rollout, minibatches=a.minibatches, entropy_coef=a.entropy,
                             gamma=a.gamma, log_std_max=a.log_std_max, init_std=a.init_std))
    meta = {"role": "coach", "env": a.env, "expert": a.expert, "success_on": a.success_on, "rigs": a.rigs,
            "speed": a.speed, "rules": a.rules, "entropy": a.entropy}
    hist, t0, log_every = [], time.time(), max(1, a.iters // 40)
    for _ in range(a.iters):
        hist.append(ppo.iterate())
        if ppo.iteration % log_every == 0:
            lam = env.last["lam"]
            low = env.pfa.theta < 0.3
            extra = {"lam": lam.mean().item(), "lam_low": lam[low].mean().item() if low.any() else float("nan")}
            print(f"[{time.time() - t0:.0f}s]", ppo.iteration,
                  {k: round(v, 5) for k, v in {**hist[-1], **extra}.items()}, flush=True)
        if a.save_every and ppo.iteration % a.save_every == 0:
            ppo.save(a.out.replace(".pt", f"_{ppo.iteration}.pt"), **meta)
    ppo.save(a.out, **meta)
    return hist


if __name__ == "__main__":
    main()
