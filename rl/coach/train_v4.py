"""Train coach v4: python -m rl.coach.train_v4 --expert data/models/deploy/expert.ts --out data/models/v4/coach_v4.pt

Recipe (see rl/coach/RESULTS.md, "Coach v4"): CoachEnvV4 over FAMILIES["train"] (held-out families are never
used), belief-based observation, asymmetric critic, behaviour-cloned warm start from MIA (tol 0.1) for --bc-iters,
then PPO on the expected-delta-theta + retained-skill reward. MPS with large batches by default.
"""
import argparse
import json
import time

import torch

from rl.coach.env_v4 import I_E, I_H, AsymActorCritic, CoachEnvV4
from rl.ppo import PPO, PPOConfig


def mia_teacher(tol):
    from rl.coach.baselines import mia_lambda
    return lambda o: (2 * mia_lambda(o[:, I_H], o[:, I_E], tol) - 1)[:, None]


def main(argv=None):
    from rl.export import load_expert_batched
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["v4", "v5"], default="v4", help="v5: route + varied slots (session_v5)")
    ap.add_argument("--lib", default="data/coach_v5/lib_train.pt")
    ap.add_argument("--expert", help="default: expert.ts (v4) / expert_v3.ts (v5)")
    ap.add_argument("--belief", help="default: coach_v4_belief.json (v4) / coach_v5_belief.json (v5)")
    ap.add_argument("--init", help="initialize the networks (not the optimizer) from this train_v4 checkpoint")
    ap.add_argument("--num-envs", type=int, default=32768)
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--rollout", type=int, default=64)
    ap.add_argument("--minibatches", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gamma", type=float, default=0.9995)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--entropy", type=float, default=0.0)
    ap.add_argument("--init-std", type=float, default=0.3)
    ap.add_argument("--log-std-max", type=float, default=-1.2)
    ap.add_argument("--teacher-tol", type=float, default=0.1)
    ap.add_argument("--bc-coef", type=float, default=5.0)
    ap.add_argument("--bc-iters", type=int, default=60)
    ap.add_argument("--reward-scale", type=float, default=10.0)
    ap.add_argument("--dep-weight", type=float, default=1.0)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--action", choices=["mia_param", "lam"], default="mia_param")
    ap.add_argument("--resume")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    torch.set_num_threads(16)
    v5 = a.task == "v5"
    a.expert = a.expert or ("data/models/deploy/expert_v3.ts" if v5 else "data/models/deploy/expert.ts")
    a.belief = a.belief or ("data/models/deploy/coach_v5_belief.json" if v5 else "data/models/deploy/coach_v4_belief.json")
    with open(a.belief) as f:
        bp = json.load(f)
    ef = load_expert_batched(a.expert, a.device)
    env = CoachEnvV4(ef, a.num_envs, a.device, a.seed, "train", bp, reward_scale=a.reward_scale,
                     dep_weight=a.dep_weight, action=a.action, task=a.task, lib=a.lib)
    cfg = PPOConfig(seed=a.seed, rollout=a.rollout, minibatches=a.minibatches, epochs=a.epochs, gamma=a.gamma,
                    gae_lambda=a.gae_lambda, lr=a.lr, target_kl=0.0, entropy_coef=a.entropy, init_std=a.init_std,
                    log_std_max=a.log_std_max)
    ppo = PPO(env, cfg)
    ppo.ac = AsymActorCritic(env.obs_dim, env.act_dim, ppo.cfg).to(ppo.device)
    ppo.opt = torch.optim.Adam(ppo.ac.parameters(), lr=a.lr)
    if a.action == "lam":
        ppo.teacher = mia_teacher(a.teacher_tol)
    ppo.cfg.bc_coef = a.bc_coef if a.bc_iters > 0 and a.action == "lam" else 0.0
    meta = {"role": "coach", "version": 4, "env": "dock", "expert": a.expert, "belief": a.belief,
            "actor_dim": ppo.ac.actor_dim, "family": "train", "gamma": a.gamma, "teacher_tol": a.teacher_tol,
            "bc_iters": a.bc_iters, "reward_scale": a.reward_scale, "dep_weight": a.dep_weight, "hold": 1,
            "learner_obs": True, "action": a.action, "task": a.task, "lib": a.lib if v5 else None, "block_s": 2400.0, "block_attempts": 15}
    if a.init:
        k = torch.load(a.init, map_location=ppo.device, weights_only=True)
        ppo.ac.load_state_dict(k["model"])
    if a.resume:
        ppo.load(a.resume)
    t0 = time.time()
    samples = a.num_envs * a.rollout
    for i in range(a.iters):
        if ppo.iteration >= a.bc_iters:
            ppo.cfg.bc_coef = 0.0
        h = ppo.iterate()
        if ppo.iteration % 5 == 0:
            lam, th = env.last["lam"], env.last["theta"]
            ex = {"lam": lam.mean().item()}
            for lo, hi in ((0.0, 0.3), (0.3, 0.6), (0.6, 1.01)):
                m = (th >= lo) & (th < hi)
                ex[f"lam_{lo:.1f}"] = lam[m].mean().item() if m.any() else float("nan")
            ex["theta"] = th.mean().item()
            el = time.time() - t0
            print(f"[{el:.0f}s] it {ppo.iteration} {samples * (i + 1) / el / 1e3:.0f}k samples/s",
                  {k: round(v, 5) for k, v in {**h, **ex}.items()}, flush=True)
        if a.save_every and ppo.iteration % a.save_every == 0:
            ppo.save(a.out.replace(".pt", f"_{ppo.iteration}.pt"), **meta)
    ppo.save(a.out, **meta)


if __name__ == "__main__":
    main()
