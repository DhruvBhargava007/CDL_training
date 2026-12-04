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

    def __init__(self, path):
        super().__init__(path)
        self.runtime = CoachV4Runtime(self.module, self.spec) if self.spec.get("stateful") else None

    def reset(self):
        """Start a new coaching block (v4: belief prior and history features; no-op for older coaches)."""
        if self.runtime is not None:
            self.runtime.reset()

    def set_block(self, attempts=None, seconds=None, prior=None):
        """v4: block length (attempts / seconds, for the progress feature) and belief prior (mu, sd) for the next
        block; no-op for older coaches."""
        if self.runtime is not None:
            t = self.runtime.tracker
            if attempts:
                t.block_attempts = int(attempts)
            if seconds:
                t.block_s = float(seconds)
            self.runtime.prior = prior

    def belief(self):
        """v4: {"mean", "std"} of the current skill belief; None for older coaches."""
        if self.runtime is None:
            return None
        m, s = self.runtime.tracker.belief.mean_std()
        return {"mean": float(m[0]), "std": float(s[0])}

    def __call__(self, obs: dict, theta: float, human: float | None = None) -> float:
        if self.runtime is not None:
            if human is None:
                raise KeyError("this coach needs the learner's steering (human_steer)")
            ek = self.spec.get("expert_keys") or list(EXPERT_KEYS)  # expert_v3: + lofisim.multi.LAYOUT_OBS
            missing = [k for k in dict.fromkeys([*EXPERT_KEYS, *ek]) if k not in obs]
            if missing:
                raise KeyError(f"missing obs keys {missing}")
            x = torch.tensor([[float(obs[k]) for k in EXPERT_KEYS]], dtype=torch.float32)
            xe = x if list(ek) == list(EXPERT_KEYS) else torch.tensor([[float(obs[k]) for k in ek]])
            return self.runtime(x, obs, theta, human, xe)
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
    ap.add_argument("--belief", help="coach v4: belief parameter JSON baked into the file (deploy.belief)")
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
        meta = torch.load(a.coach, map_location="cpu", weights_only=True).get("meta", {})
        if meta.get("version") == 4:
            export_v4(a.coach, path, a.expert_ts or meta["expert"], a.belief or meta["belief"])
        else:
            export(a.coach, path, "coach", a.expert_ts)
        c = Coach(path)
        probe = {**probe, **{k: 0.1 for k in c.spec.get("expert_keys", [])}}
        args = (probe, 0.5, 0.0) if c.needs_human else (probe, 0.5)
        print(path.name, f"{_latency(c, *args):.3f} ms/call")



# ---------------------------------------------------------------------------------------------------------------
# Coach v4 (rl/coach/train_v4.py). The external call contract is the v3 one: keys EXPERT_KEYS + theta + human_steer,
# called as Coach(obs, theta, human), so deploy/coach.py loads it unchanged. Internally the file is STATEFUL: the
# Coach object runs rl.coach.features.CoachTracker on the stream of (obs, expert command, human command) and feeds
# the 41-feature actor input [EXPERT_KEYS, FEATURE_KEYS]. `theta` is used as the belief prior mean (deploy's
# --theta-estimate) at the first call and after reset(); the belief then updates from the passes it detects in the
# obs. Call reset() at the start of a coaching block (a new Coach object does the same). Optional obs keys
# "phase_route", "box_width", "box_depth" feed the route-phase and slot-geometry features (defaults 0, 3.7, 18).
# Assumes one call per 0.1 s control tick (deploy.dock.CONTROL_DT). spec.json holds the belief parameters
# ("belief"), so a refit from pilot data is a re-export with --belief.
# ---------------------------------------------------------------------------------------------------------------
class _CoachV4(nn.Module):
    def __init__(self, expert, mean, var, clip: float, actor, mode: str = "mia_param"):
        super().__init__()
        self.expert = expert
        self.register_buffer("mean", mean.clone())
        self.register_buffer("std", (var + 1e-6).sqrt())
        self.clip = clip
        self.actor = actor
        self.mode = mode
        self.i_e = len(EXPERT_KEYS) + 2  # FEATURE_KEYS expert_cmd, human_cmd
        self.i_h = len(EXPERT_KEYS) + 3

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x (B, 41) = [EXPERT_KEYS, FEATURE_KEYS] -> lam (B,) (rl.coach.env_v4.decode_lam)."""
        z = ((x - self.mean) / self.std).clamp(-self.clip, self.clip)
        a = self.actor(z)
        if self.mode == "lam":
            return (0.5 + 0.5 * a[:, 0]).clamp(0.0, 1.0)
        tol = 0.02 + 0.6 * torch.sigmoid(a[:, 0])
        gain = 2.0 * torch.sigmoid(a[:, 1])
        gap = (x[:, self.i_h] - x[:, self.i_e]).abs()
        mia = torch.where(gap > tol, 1.0 - tol / gap.clamp(min=1e-6), torch.zeros_like(gap))
        return (gain * mia).clamp(0.0, 1.0)

    @torch.jit.export
    def expert_cmd(self, obs: torch.Tensor) -> torch.Tensor:
        return self.expert(obs).reshape(-1)


def export_v4(ckpt, out, expert_ts, belief_json):
    from rl.coach.env_v4 import load_v4
    from rl.coach.features import FEATURE_KEYS
    ac, meta = load_v4(ckpt, "cpu")
    k = ac.actor_dim
    if k != len(EXPERT_KEYS) + len(FEATURE_KEYS):
        raise ValueError(f"actor dim {k} != {len(EXPERT_KEYS)} + {len(FEATURE_KEYS)}")
    with open(belief_json) as f:
        belief = json.load(f)
    extra = {"spec.json": ""}
    exp_mod = torch.jit.load(str(expert_ts), map_location="cpu", _extra_files=extra)
    expert_keys = json.loads(extra["spec.json"] or "{}").get("keys") or list(EXPERT_KEYS)
    m = _CoachV4(exp_mod, ac.norm.mean[:k], ac.norm.var[:k],
                 ac.norm.clip, ac.actor, meta.get("action", "lam")).eval()
    ts = torch.jit.script(m)
    spec = {"kind": "coach", "version": 4, "stateful": True, "keys": list(EXPERT_KEYS) + ["theta", "human_steer"],
            "feature_keys": list(FEATURE_KEYS), "belief": belief, "belief_file": str(belief_json),
            "expert_keys": list(expert_keys),
            "block_s": meta.get("block_s", 2400.0), "block_attempts": meta.get("block_attempts", 15),
            "source": str(ckpt), "meta": {**meta, "expert_feature": str(expert_ts)}}
    torch.jit.save(ts, out, _extra_files={"spec.json": json.dumps(spec)})
    return spec


class CoachV4Runtime:
    """Stateful wrapper used by Coach for v4 files (B = 1, CPU)."""

    def __init__(self, module, spec):
        from rl.coach.features import CoachTracker
        self.module, self.spec = module, spec
        self.tracker = CoachTracker(1, spec["belief"], "cpu", spec.get("block_s", 2400.0),
                                    spec.get("block_attempts", 15))
        self.started = False
        self.last_features = None
        self.prior = None  # (mu, sd) overriding theta / the default prior sd at the block start

    def reset(self):
        self.started = False
        self.tracker.prev = None

    def __call__(self, x_base: torch.Tensor, obs: dict, theta: float, human: float, x_expert=None) -> float:
        t = self.tracker
        if not self.started:
            one = torch.ones(1, dtype=torch.bool)
            if self.prior is None:
                t.reset_session(one, float(theta))
            else:
                t.reset_session(one, float(self.prior[0]))
                t.belief.reset(one, float(self.prior[0]), float(self.prior[1]))
            self.started = True
        t.box = (float(obs.get("box_width", 3.7)), float(obs.get("box_depth", 18.0)))  # deploy.coach.context_keys
        t.phase = torch.tensor([float(obs.get("phase_route", 0.0))])
        with torch.no_grad():
            e = self.module.expert_cmd(x_base if x_expert is None else x_expert)
            f = t.step(x_base, e, torch.tensor([float(human)]))
            lam = self.module(torch.cat([x_base, f], -1))
        t.record_lam(lam)
        self.last_features = f[0]
        return float(lam[0])


if __name__ == "__main__":
    main()
