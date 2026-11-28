"""Train the coach: python -m rl.coach.train --env dock --expert data/expert.pt --iters 2000 --out data/coach.pt

--expert is a checkpoint from rl.expert.train, or "scripted" (toy rule / lofisim planner; stand-in only),
or an exported expert .ts file (rl.export).

Defaults (v2, see rl/coach/RESULTS.md): guidance PFA (practice credit), lam held for 10 steps (1 s at dt 0.1),
Rao-Blackwellized expected reward, coach episodes that do not end at a theta change. --pfa-model paper --hold 1
--reward sampled --end-on-theta-change reproduces the original (paper Alg. 1) setup.
The shipped coach_v2 recipe (hold 1, expert feature, behaviour-cloned warm start from the state-only wheel-MIA rule,
then PPO on the expected-delta-theta reward) is in rl/coach/RESULTS.md. ASSUMPTION: the warm start is ours, not the
paper's; pure PPO from scratch learned a lam that falls with theta but stayed behind MIA within our compute budget.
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
    if str(spec).endswith(".ts"):
        from rl.export import load_expert_batched
        return load_expert_batched(spec, device)
    ac, meta = load_policy(spec, device)
    if meta.get("role") != "expert" or meta.get("env") != kind:
        raise ValueError(f"{spec} is not an expert checkpoint for env {kind}")
    if hasattr(ac.norm, "mean") and ac.norm.mean.numel() != env.obs_dim:
        raise ValueError(f"{spec} expects obs dim {ac.norm.mean.numel()}, env has {env.obs_dim} (--rigs?)")
    return lambda obs: ac.act(obs)[:, 0].clamp(-1, 1)


def make_teacher(spec, expert_obs, learner_obs=False):
    """Raw-action teacher on the coach obs. ASSUMPTION: a warm start only.
    wmia:tol,tol_slope,floor0,floor_slope  state-only MIA on the road-wheel angle (needs --expert-obs)
    mia:tol,tol_slope,floor0,floor_slope   MIA on the learner's command (needs --learner-obs)
    Obs tail: [theta, e] with expert_obs, [theta, e, h, h - e] with learner_obs."""
    from rl.coach.baselines import wheel_mia_lambda
    from rl.export import EXPERT_KEYS
    kind, _, args = spec.partition(":")
    vals = [float(x) for x in args.split(",")] if args else []
    kw = dict(zip(("tol", "tol_slope", "floor0", "floor_slope"), vals))
    i_th, i_e = (-4, -3) if learner_obs else (-2, -1)
    if kind == "wmia" and (expert_obs or learner_obs):
        i_src = EXPERT_KEYS.index("steer")
    elif kind == "mia" and learner_obs:
        i_src = -2
    else:
        raise ValueError("teacher must be wmia:... (needs --expert-obs) or mia:... (needs --learner-obs)")
    return lambda o: (2 * wheel_mia_lambda(o[:, i_src], o[:, i_e], o[:, i_th], **kw) - 1)[:, None]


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
    ap.add_argument("--pfa-model", choices=["paper", "guidance"], default="guidance")
    ap.add_argument("--hold", type=int, default=10, help="coach decision interval in base steps")
    ap.add_argument("--reward", choices=["sampled", "expected"], default="expected")
    ap.add_argument("--end-on-theta-change", action="store_true", help="paper Alg. 1 episodes (needs --hold 1)")
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--expert-obs", action="store_true", help="expert command as an extra coach feature")
    ap.add_argument("--learner-obs", action="store_true",
                    help="coach v3: also observe the learner's command h and h - e (deploy key human_steer)")
    ap.add_argument("--target-kl", type=float, default=0.01, help="<= 0 keeps the learning rate fixed")
    ap.add_argument("--teacher", help="wmia:... or mia:tol,tol_slope,floor0,floor_slope: behaviour-clone that "
                    "rule (rl.coach.baselines.wheel_mia_lambda) as a warm start; see make_teacher")
    ap.add_argument("--bc-coef", type=float, default=0.0)
    ap.add_argument("--bc-iters", type=int, default=0, help="iterations with --bc-coef, then bc is switched off")
    ap.add_argument("--gear", choices=["stopaware", "skill"], default="stopaware",
                    help="novice gear model for --speed skill/mix (rl.learner.gear); skill = original late stop")
    ap.add_argument("--resume", help="checkpoint of this run to continue from (model, optimizer, lr, iteration)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads or 16)  # CPU parts only
    kw = {"randomize": a.randomize, "reset_to": "checkpoint", "speed": a.speed, "rigs": a.rigs,
          "rules": a.rules} \
        if a.env == "dock" else {}
    base = make_env(a.env, a.num_envs, a.device, a.seed, **kw)
    if a.gear == "stopaware":
        from rl.learner.gear import use_stop_aware
        use_stop_aware(base, a.seed)
    env = CoachEnv(base, expert_fn(a.expert, a.env, base, a.device), max_steps=a.max_steps, seed=a.seed,
                   success_on=a.success_on, pfa_model=a.pfa_model, hold=a.hold, reward=a.reward,
                   end_on_theta_change=a.end_on_theta_change, expert_obs=a.expert_obs,
                   learner_obs=a.learner_obs)
    ppo = PPO(env, PPOConfig(seed=a.seed, rollout=a.rollout, minibatches=a.minibatches, entropy_coef=a.entropy,
                             gamma=a.gamma, log_std_max=a.log_std_max, init_std=a.init_std,
                             gae_lambda=a.gae_lambda, lr=a.lr, target_kl=a.target_kl))
    meta = {"role": "coach", "env": a.env, "expert": a.expert, "success_on": a.success_on, "rigs": a.rigs,
            "speed": a.speed, "rules": a.rules, "entropy": a.entropy, "pfa_model": a.pfa_model, "hold": a.hold,
            "reward": a.reward, "end_on_theta_change": a.end_on_theta_change, "gamma": a.gamma,
            "expert_obs": a.expert_obs or a.learner_obs, "learner_obs": a.learner_obs, "teacher": a.teacher,
            "bc_iters": a.bc_iters, "gear": a.gear}
    if a.teacher:
        ppo.teacher = make_teacher(a.teacher, a.expert_obs, a.learner_obs)
        ppo.cfg.bc_coef = a.bc_coef
    if a.resume:
        ppo.load(a.resume)
    hist, t0, log_every = [], time.time(), max(1, a.iters // 40)
    for i in range(a.iters):
        if a.teacher and i == a.bc_iters:
            ppo.cfg.bc_coef = 0.0
        hist.append(ppo.iterate())
        if ppo.iteration % log_every == 0:
            lam, th = env.last["lam"], env.pfa.theta
            extra = {"lam": lam.mean().item()}
            for lo, hi in ((0.0, 0.2), (0.4, 0.6), (0.8, 1.01)):
                m = (th >= lo) & (th < hi)
                extra[f"lam_{lo:.1f}"] = lam[m].mean().item() if m.any() else float("nan")
            print(f"[{time.time() - t0:.0f}s]", ppo.iteration,
                  {k: round(v, 5) for k, v in {**hist[-1], **extra}.items()}, flush=True)
        if a.save_every and ppo.iteration % a.save_every == 0:
            ppo.save(a.out.replace(".pt", f"_{ppo.iteration}.pt"), **meta)
    ppo.save(a.out, **meta)
    return hist


if __name__ == "__main__":
    main()
