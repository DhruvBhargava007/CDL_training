"""Deploy-friendly policy files (TorchScript, CPU) and a tiny loader for the ATS runner.

    python -m rl.export --expert data/models/expert.pt --coach data/models/coach.pt --out data/models/deploy
    python -m rl.export --coach data/models/coach_v2.pt --coach-name coach_v2 --out data/models/deploy
    from rl.export import Expert, Coach
    expert = Expert("data/models/deploy/expert.ts");  steer = expert(obs)          # float in [-1, 1]
    coach = Coach("data/models/deploy/coach.ts");     lam = coach(obs, theta)      # float in [0, 1]

Each .ts file is self-contained: observation normalization (running mean/var from training) and the actor are
baked into the scripted module, and the exact key order is stored in the file (extra file "spec.json").
Inference is the deterministic actor mean. The scripted module also takes a (B, D) tensor for batched use.

OBSERVATION DICT (all floats; SI inputs, scaled exactly as below; scenario frame of scenarios/*.yaml).
Box frame: u = metres to the right of the into-the-box direction, depth = metres past the box opening
(inside > 0). "a" = wrap(into_yaw + pi - tractor_yaw), theta = wrap(into_yaw + pi - trailer_yaw).
  tractor_u      u of the tractor rear-axle centre / 20
  tractor_depth  depth of the tractor rear-axle centre / 20
  tractor_sin    sin(a)
  tractor_cos    cos(a)
  axle_u         u of the trailer axle (L2 behind the kingpin) / 20
  axle_depth     depth of the trailer axle / 20
  trailer_sin    sin(theta)
  trailer_cos    cos(theta)
  hitch_sin      sin(hitch), hitch = trailer_yaw - tractor_yaw (rad)
  hitch_cos      cos(hitch)
  speed          signed speed of the tractor along its heading (m/s, reverse < 0) / 2
  steer          current road-wheel (bicycle) angle / max_steer  (NOT the left wheel angle)
  gear           engaged direction: -1 reverse, 0 neutral, +1 forward
  rear_u         u of the trailer rear centre / 2
  rear_depth     depth of the trailer rear centre / 20
  clearance      min body-to-cone-surface distance (m), clamped to [-1, 5], / 5
  next_is_c1     1 if the next checkpoint is C1 else 0
  next_is_c2     1 if the next checkpoint is C2 else 0
  next_is_c3     1 if the next checkpoint is C3 (or later) else 0
  time_frac      attempt time / time_limit_s (300 s)
  wanted_gear    the human's chosen motion (lever/pedal intent): -1 reverse, 0 stop, +1 forward
  L1             tractor wheelbase (m), raw
  hitch_offset   fifth wheel ahead of the tractor rear axle (m), raw
  L2             kingpin to trailer axle (m), raw
  max_steer      max bicycle road-wheel angle (rad), raw
Coach: the same dict, plus theta (skill estimate in [0, 1]) passed separately. Coach v3 files also declare
  human_steer    the learner's current steering command, normalized like the expert output ([-1, 1], left +)
and are called as coach(obs, theta, human).
Output: expert -> normalized steering in [-1, 1], left positive. coach -> lam in [0, 1];
executed = lam * expert + (1 - lam) * human.
"""
import argparse
import json
import time

import torch
from torch import nn

from lofisim.env import OBS as ENV_OBS
from rl.rigs import RIG_KEYS

EXPERT_KEYS = tuple(ENV_OBS) + RIG_KEYS


class _Policy(nn.Module):
    def __init__(self, mean, var, clip: float, actor, kind: str):
        super().__init__()
        self.register_buffer("mean", mean.clone())
        self.register_buffer("std", (var + 1e-6).sqrt())
        self.clip = clip
        self.actor = actor
        self.is_coach = kind == "coach"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = ((x - self.mean) / self.std).clamp(-self.clip, self.clip)
        a = self.actor(z)[:, 0]
        if self.is_coach:
            return (0.5 + 0.5 * a).clamp(0.0, 1.0)
        return a.clamp(-1.0, 1.0)


class _CoachWithExpert(nn.Module):
    """Coach trained with expert_obs: computes the expert command from the same obs and appends it as a feature,
    so the input contract (EXPERT_KEYS + theta) is unchanged."""

    def __init__(self, expert, coach: _Policy):
        super().__init__()
        self.expert = expert
        self.coach = coach

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e = self.expert(x[:, :-1]).reshape(-1, 1)
        return self.coach(torch.cat([x, e], -1))


class _CoachWithLearner(nn.Module):
    """Coach v3 (trained with learner_obs). Input [EXPERT_KEYS, theta, human_steer]; computes the expert command
    and feeds [obs, theta, e, h, h - e], the training feature layout of rl.coach.env.CoachEnv."""

    def __init__(self, expert, coach: _Policy):
        super().__init__()
        self.expert = expert
        self.coach = coach

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base, h = x[:, :-2], x[:, -1:]
        e = self.expert(base).reshape(-1, 1)
        return self.coach(torch.cat([x[:, :-1], e, h, h - e], -1))


def export(ckpt, out, kind, expert_ts=None):
    """expert_ts: exported expert used as a coach feature (coach trained with expert_obs); default meta["expert"]."""
    from rl.ppo import load_policy
    ac, meta = load_policy(ckpt, "cpu")
    if meta.get("role") != kind:
        raise ValueError(f"{ckpt} is a {meta.get('role')} checkpoint, not {kind}")
    with_learner = kind == "coach" and bool(meta.get("learner_obs"))
    with_expert = kind == "coach" and (bool(meta.get("expert_obs")) or with_learner)
    keys = list(EXPERT_KEYS) + (["theta"] if kind == "coach" else []) + (["human_steer"] if with_learner else [])
    feats = len(EXPERT_KEYS) + 1 + int(with_expert) + 2 * int(with_learner) if kind == "coach" else len(keys)
    if ac.norm.mean.numel() != feats:
        raise ValueError(f"obs dim {ac.norm.mean.numel()} != {len(keys)} keys: train with --rigs")
    m = _Policy(ac.norm.mean, ac.norm.var, ac.norm.clip, ac.actor, kind).eval()
    if with_expert:
        src = expert_ts or meta.get("expert")
        if not str(src).endswith(".ts"):
            raise ValueError("coach uses the expert as a feature: pass the exported expert .ts")
        wrap = _CoachWithLearner if with_learner else _CoachWithExpert
        m = wrap(torch.jit.load(str(src), map_location="cpu"), m).eval()
        meta = {**meta, "expert_feature": str(src)}
    ts = torch.jit.script(m)
    spec = {"kind": kind, "keys": keys, "source": str(ckpt), "meta": meta}
    torch.jit.save(ts, out, _extra_files={"spec.json": json.dumps(spec)})
    return spec


class _Loaded:
    def __init__(self, path):
        extra = {"spec.json": ""}
        self.module = torch.jit.load(path, map_location="cpu", _extra_files=extra)
        self.spec = json.loads(extra["spec.json"])
        self.keys = self.spec["keys"]

    def vector(self, obs: dict):
        missing = [k for k in self.keys if k not in obs]
        if missing:
            raise KeyError(f"missing obs keys {missing}")
        return torch.tensor([[float(obs[k]) for k in self.keys]], dtype=torch.float32)


class Expert(_Loaded):
    def __call__(self, obs: dict) -> float:
        with torch.no_grad():
            return float(self.module(self.vector(obs))[0])


class Coach(_Loaded):
    """lam = coach(obs, theta[, human]). A coach whose spec declares "human_steer" (v3) needs the learner's current
    normalized steering command `human`; older coaches ignore it."""

    @property
    def needs_human(self) -> bool:
        return "human_steer" in self.keys

    def __call__(self, obs: dict, theta: float, human: float | None = None) -> float:
        extra = {"theta": theta}
        if self.needs_human:
            if human is None:
                raise KeyError("this coach needs the learner's steering (human_steer)")
            extra["human_steer"] = human
        with torch.no_grad():
            return float(self.module(self.vector({**obs, **extra}))[0])


def load_expert_batched(path, device="cpu"):
    """(B, D) obs tensor -> (B,) steering, from a training checkpoint (.pt) or an exported .ts file."""
    if str(path).endswith(".ts"):
        m = torch.jit.load(path, map_location=device)
        return lambda obs: m(obs.to(device)).to(obs.device)
    from rl.ppo import load_policy
    ac, _ = load_policy(path, device)
    return lambda obs: ac.act(obs.to(device))[:, 0].clamp(-1, 1).to(obs.device)


def obs_dict(row, keys=EXPERT_KEYS):
    """One row of a lofisim/adapter observation tensor -> dict (for tests and replay)."""
    return {k: float(v) for k, v in zip(keys, row.tolist())}


def _latency(f, *args, n=2000):
    for _ in range(50):
        f(*args)
    t = time.perf_counter()
    for _ in range(n):
        f(*args)
    return (time.perf_counter() - t) / n * 1e3


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--expert")
    ap.add_argument("--coach")
    ap.add_argument("--out", required=True, help="directory")
    ap.add_argument("--coach-name", default="coach", help="file stem of the coach export (e.g. coach_v2)")
    ap.add_argument("--expert-ts", help="expert .ts baked into a coach trained with --expert-obs")
    a = ap.parse_args(argv)
    from pathlib import Path
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    probe = {k: 0.1 for k in EXPERT_KEYS}
    if a.expert:
        export(a.expert, out / "expert.ts", "expert")
        e = Expert(out / "expert.ts")
        print("expert.ts", f"{_latency(e, probe):.3f} ms/call")
    if a.coach:
        path = out / f"{a.coach_name}.ts"
        export(a.coach, path, "coach", a.expert_ts)
        c = Coach(path)
        args = (probe, 0.5, 0.0) if c.needs_human else (probe, 0.5)
        print(path.name, f"{_latency(c, *args):.3f} ms/call")


if __name__ == "__main__":
    main()
