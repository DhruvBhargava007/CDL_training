"""rl adapter for lofisim.multi.MultiDockEnv (one slot layout per env) + layout pools for training/evaluation.

    pool = make_pool(n=4096, seed=0, device="mps")            # trained layout first, then random layouts
    ad = MultiAdapter(8192, pool, device="mps", speed="mix", rigs=True)
    ad.set_mix(p_orig)                                         # curriculum: share of attempts on the trained layout

Observation (obs_dim 32): EXPERT_KEYS (the 21 DockEnv columns + the 4 rig parameters, exactly the deployed
expert.ts contract) followed by lofisim.multi.LAYOUT_OBS (7 keys). Old 25-key experts read obs[:, :25]
(old_policy()).
"""
import copy
import random

import torch

from lofisim import kinematics as K
from lofisim.multi import LAYOUT_OBS, LayoutPool, MultiDockEnv, in_polygon_b
from lofisim.slots import LayoutDist, base_spec, sample_spec
from rl.adapter import DockAdapter
from rl.learner.gear import GearSignals, SkillGear
from rl.protocol import Step
from rl.rigs import RIG_KEYS, RigMixture, rig_obs

N_BASE = 21
V3_KEYS_EXTRA = LAYOUT_OBS


MAP_SCENARIOS = ("scenarios/alley_dock_v1_vnl56_map_factory_frenzy.yaml",
                 "scenarios/alley_dock_v1_vnl56_map_council_bluffs_whs.yaml")


def prune_obstacles(spec, pad=4.0):
    """Copy of spec with obstacles (incl. obstacles_world) in the scenario frame, keeping only those whose centre
    lies within the yard bounding box grown by `pad` + their own size (the others can never be touched without a
    hard stop). Keeps per-step cost down when a map spec with ~150 obstacles shares a pool."""
    from lofisim import scenario as S
    out = copy.deepcopy(spec)
    xs = [p[0] for p in spec["yard"]["polygon"]]
    zs = [p[1] for p in spec["yard"]["polygon"]]
    keep = []
    for o in S.obstacles_of(spec):
        r = o.get("radius") or max(o["half_length"], o["half_width"])
        x, z = o["center"]
        if min(xs) - pad - r <= x <= max(xs) + pad + r and min(zs) - pad - r <= z <= max(zs) + pad + r:
            keep.append(o)
    out["obstacles"] = keep
    out.pop("obstacles_world", None)
    return out


def map_specs(paths=MAP_SCENARIOS):
    from pathlib import Path

    import yaml
    root = Path(__file__).resolve().parents[2]
    return [prune_obstacles(yaml.safe_load((root / p).read_text())) for p in paths]


def make_specs(n, seed=0, dist: LayoutDist | None = None, base=None, include_trained=True, maps=0):
    """[trained layout] + n random layouts + `maps` copies of each map-derived scenario (MAP_SCENARIOS)."""
    base = base or base_spec()
    rng = random.Random(seed)
    out = [copy.deepcopy(base)] if include_trained else []
    out += [sample_spec(rng, dist or LayoutDist(), base, name=f"slot_{seed}_{i}") for i in range(n)]
    if maps:
        out += map_specs() * maps
    return out


def make_pool(n=4096, seed=0, device="cpu", dist=None, include_trained=True, maps=0, max_obstacles=None):
    return LayoutPool(make_specs(n, seed, dist, include_trained=include_trained, maps=maps), device, max_obstacles)


class MultiAdapter(DockAdapter):
    """DockAdapter over MultiDockEnv. Layout 0 of the pool is "the trained layout" for set_mix()."""

    def __init__(self, num_envs, pool, device="cpu", seed=0, speed="mix", gear_params=None, rigs=True,
                 mix_skill=0.5, shaping_gamma=None, layout_seed=None, **kw):
        if speed not in ("human", "skill", "mix"):
            raise ValueError("bad speed")
        if rigs:
            kw.setdefault("ranges", RigMixture())
            kw.setdefault("start_noise", (1.0, 0.05, 0.05))
        self.env = MultiDockEnv(num_envs, pool, device=device, seed=seed,
                                speed_mode="human" if speed == "human" else "action",
                                layout_seed=seed + 101 if layout_seed is None else layout_seed, **kw)
        self.pool = pool
        self.rig_obs = bool(rigs)
        self.num_envs, self.act_dim = num_envs, 1
        self.obs_dim = N_BASE + 4 * self.rig_obs + len(LAYOUT_OBS)
        self.dt, self.device = self.env.dt, self.env.device
        self.gear = SkillGear(num_envs, self.dt, gear_params, seed, self.device) if speed != "human" else None
        self.speed, self.mix_skill, self.shaping_gamma = speed, mix_skill, shaping_gamma
        self.gen = torch.Generator(self.device).manual_seed(seed)
        self.theta, self.theta_given = torch.rand(num_envs, generator=self.gen, device=self.device), False
        self.use_skill = torch.full((num_envs,), speed == "skill", device=self.device)
        if speed == "mix":
            self.use_skill = torch.rand(num_envs, generator=self.gen, device=self.device) < mix_skill

    def set_mix(self, p_orig, weights=None):
        """Layout draw probabilities: p_orig on layout 0 (trained), the rest spread by `weights` (pool.n - 1,
        default uniform) over the random layouts."""
        n = self.pool.n
        w = torch.ones(n - 1, device=self.device) if weights is None else torch.as_tensor(weights,
                                                                                         device=self.device)
        w = (1 - p_orig) * w / w.sum()
        self.env.layout_weights = torch.cat([torch.tensor([p_orig], device=self.device), w])

    def _cat(self, obs, params=None):
        p = self.env.params if params is None else params
        parts = [obs[:, :N_BASE]] + ([rig_obs(p)] if self.rig_obs else []) + [obs[:, N_BASE:]]
        return torch.cat(parts, -1)

    def _signals(self):
        e = self.env
        st, sc, err = e.state, e.sc, e.sc.trailer_errors(e.state, e.params)
        box = err["depth"]
        nose = e.params.L1 + sc.spec["rig"]["tractor"]["front_overhang"] + 2.0
        ahead = st[:, :2] + nose[:, None] * K.fwd(st[:, K.YAW])
        el = torch.minimum(torch.full_like(e.width, 0.28), e.max_lateral + 0.13)
        bad = (box > -1.5) & (box < 1.0) & ((err["rear_u"].abs() > el) | (err["theta"].abs() > 0.10))
        return GearSignals(
            pos=st[:, :2], hitch=st[:, K.HITCH].abs(), misaligned=bad,
            parked=(box > e.min_depth + 0.3) & (err["lateral"].abs() < e.max_lateral),
            forward_clear=in_polygon_b(ahead[:, None], e.poly)[:, 0], fresh=e.time < self.dt / 2,
            reverse_gear=e.gear < 0)

    def step(self, action):
        action = action.reshape(self.num_envs, -1)[:, :1]
        if self.gear is not None:
            mode = self.gear(self.theta, self._signals())
            if self.speed == "mix":
                mode = torch.where(self.use_skill, mode, self.env.human())
            action = torch.cat([action, mode[:, None].to(action.dtype)], -1)
        e = self.env
        before = copy.copy(e.params)
        md_before = e.min_depth.clone()
        if self.shaping_gamma is not None:
            phi0 = e._potential(e.sc.trailer_errors(e.state, e.params))
        obs, reward, term, trunc, info = e.step(action)
        done = term | trunc
        if self.shaping_gamma is not None:  # as DockAdapter, with the pre-reset layout's C3 depth for ended rows
            phi_end = e._potential(e.sc.trailer_errors(info["final_state"], before), md_before)
            phi_now = e._potential(e.sc.trailer_errors(e.state, e.params))
            fix = e.w["progress"] * (self.shaping_gamma * torch.where(done, phi_end, phi_now) - phi0)
            reward = reward - info["reward_terms"]["progress"] + fix
            info["reward_terms"]["progress"] = fix
        obs = self._cat(obs)
        info["final_obs"] = torch.where(done[:, None], self._cat(info["final_obs"], before), obs)
        self.last_info = info
        if done.any():
            self._reset_driver(done)
        rescued = info.get("rescued", torch.zeros_like(done))
        return Step(obs, reward, term, trunc, info["final_obs"], info["checkpoint_hit"],
                    (info["failure"] > 0) | rescued, self.direction)


def old_policy(f):
    """Wrap a 25-key expert (B, 25) -> (B,) so it reads the first 25 columns of the 32-key observation."""
    n = N_BASE + len(RIG_KEYS)
    return lambda obs: f(obs[:, :n])
