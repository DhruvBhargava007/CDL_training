"""Expert sweep library in the BOX frame: one library per slot geometry (box width / depth, cones, rig, layout side,
expert), shared by every yard and every map location; obstacles and the yard are applied at query time.

    uv run --no-sync python -m lofisim.sweeps --scenario scenarios/<any>.yaml [--expert ...] [--rebuild]
    from lofisim.sweeps import library, for_spec, plan
    lib = library(spec, expert)                      # cached in data/route/lib/sweeps_box_<key>.pt, built on demand
    sw = for_spec(lib, spec)                         # a lofisim.route.Sweeps in this spec's scenario frame
    dock = lofisim.route.plan_docking(sc, params, start, sw, cfg)

What lofisim.route.plan_docking needs is a Sweeps: candidate handoff poses, their simulated success, the grid cells
the rig covered in successful expert dockings from each, and clearance(sc) against the scenario's obstacles.
rl.expert.anywhere --build-sweeps makes one per complete scenario (yard, start and box all in the key), ~12 min on
this Mac, so a new map slot always needed a rebuild. Here:

- Layout independence. The expert observes only the box frame (pose relative to the box, cones, its own state; see
  lofisim.env._obs: no yard, no obstacles), so its sweep depends only on the box geometry, the cones in the box
  frame, the rig, the rules and the side the rig starts on. The library is built in the canonical box frame
  (lofisim.slots.canonical_spec: opening at the origin, into = -z) with a yard much larger than any sweep, so the
  yard never ends a rollout. Cache key = geometry_key(spec, expert): rig, box width / depth, cones (box frame),
  checkpoints, failure and rescue rules, side, the expert file's hash and the build settings. Every slot with the
  same shape (e.g. all 3.7 x 18 m spawn-point docks of a warehouse) shares one file.
- Query time (for_spec): poses and cells are mapped into the spec's scenario frame; a candidate whose swept cells
  leave the spec's yard polygon gets success 0 (plan_docking then skips it); clearance(sc) is computed once per grid
  cell (distance field), not per candidate, so a map scenario with 150 obstacles costs well under a second. The
  candidate nearest the spec's own start (within 0.3 m / 2 deg) is moved to row 0, which plan_docking prefers.
- Build: candidates = the trained set-up pose (base spec start, mirrored to the spec's side) at x0.8 / x1 / x1.2
  (the start variants ats_map.scenario writes) plus a grid around it (BuildConfig: +-15 m / +-12 m in 3 m steps,
  heading +-20 deg in 10 deg steps), `rollouts` each with handoff errors like the route tracker's
  (rl.expert.anywhere.arrival_noise numbers), randomized speed / timing (rl.expert.evaluate.scenario_ranges). The
  rollouts are split over all CPU cores (spawned processes, one torch thread each); a rollout still running after
  `max_time_s` of game time (default: the spec's time limit; at the trained creep speeds a docking from a noisy
  handoff often takes more than 150 s) counts as a failure. Build time is printed and stored in the file's meta.
- The slot lane is not checked against obstacles: cells inside the box or its extension `lane_end` m past the
  back line (|u| <= width / 2 + 0.3) are left out of clearance(), because the dock face / wall at the end of a real
  dock slot is where the trailer is meant to stop (a sweep that reaches into it is an overshoot the scorer counts).
  Obstacles INSIDE the box are a feasibility question of their own (deploy.auto refuses such a slot).

Slot-shape experts (expert_v3, 32-key observation with lofisim.multi.LAYOUT_OBS) see the yard and obstacles, so for
them the cache key also holds the yard polygon and obstacles in the box frame and the rollouts run in the spec's own
yard with its obstacles (observes_layout, build_spec(layout=True)): one library per layout instead of per box shape.

Convention kept from rl.expert.anywhere.sweep_rollouts: checkpoint C1 (trailer swing relative to the spec start)
counts as crossed at the first step, so the candidates do not depend on the spec's start heading.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
import yaml

from . import kinematics as K
from . import scenario as S
from .route import Grid, Sweeps, footprint_points, obstacle_distance
from .slots import BoxFrame, canonical_spec, side_of

ROOT = Path(__file__).resolve().parents[1]
LIB_DIR = ROOT / "data/route/lib"
BASE = ROOT / "scenarios/alley_dock_v1_vnl56.yaml"
KEY_SPEC = ("checkpoints", "failure", "rescue")
NOISE = (1.0, 0.28, 0.7, 0.08)  # rl.expert.anywhere.arrival_noise defaults (measured on 128 tracker routes)


@dataclass(frozen=True)
class BuildConfig:
    step: float = 3.0              # m between grid candidates
    span_x: float = 15.0           # m each side of the set-up pose (box-frame u)
    span_z: float = 12.0           # m each side (box-frame depth)
    yaws_deg: tuple = (-20.0, -10.0, 0.0, 10.0, 20.0)
    scales: tuple = (0.8, 1.0, 1.2)  # start variants relative to the opening (ats_map.scenario start_candidates)
    rollouts: int = 8              # per candidate
    res: float = 0.5               # m grid cell
    max_time_s: float = None       # game s per rollout (None: the spec's time limit); still running = failure
    noise: tuple = NOISE
    seed: int = 3
    chunk: int = 192               # rollouts per worker job


def _wrap(a):
    return math.pi - (math.pi - a) % (2 * math.pi)


def expert_hash(expert):
    if expert in (None, "planner"):
        return str(expert)
    h = hashlib.sha1(Path(expert).read_bytes()).hexdigest()[:12]
    return h


def _canon_cones(spec):
    bf = BoxFrame(spec["box"])
    out = []
    for q in spec["cones"]["positions"]:
        u, d = bf.from_world(q)
        out.append([round(u, 3), round(-d, 3)])
    return sorted(out)


def observes_layout(expert):
    """True for a slot-shape expert (contract expert_v3: 32 keys = rl.export.EXPERT_KEYS + lofisim.multi.LAYOUT_OBS)
    whose input includes the yard (front room, yard clearance) and obstacles (room left / right, obstacle
    clearance): its sweeps then depend on the whole layout, not only the box."""
    if expert in (None, "planner"):
        return False
    from rl.expert.evaluate import expert_obs_dim
    try:
        return expert_obs_dim(expert) > 25
    except Exception:  # noqa: BLE001 - unreadable: treat as a box-frame expert
        return False


def _layout_hash(spec):
    """Yard polygon and obstacles in the canonical box frame (rounded), for layout-observing experts."""
    c = canonical_spec(spec)
    obst = [[o["type"], *[round(float(v), 2) for v in o["center"]],
             *[round(float(o.get(k, 0.0)), 2) for k in ("yaw", "half_length", "half_width", "radius")]]
            for o in c["obstacles"]]
    return {"yard": [[round(float(v), 2) for v in p] for p in c["yard"]["polygon"]], "obstacles": sorted(obst)}


def geometry_key(spec, expert, cfg: BuildConfig = BuildConfig()):
    """Short hash of everything the box-frame sweeps depend on (not the yard, obstacles, start, world_origin),
    plus the yard and obstacles (box frame) when the expert observes them (observes_layout)."""
    d = {"rig": spec["rig"], "box": [round(float(spec["box"]["width"]), 3), round(float(spec["box"]["depth"]), 3)],
         "cones": _canon_cones(spec), "cone_radius": spec["cones"]["radius"], "side": side_of(spec),
         "expert": expert_hash(expert), "cfg": asdict(cfg), **{k: spec.get(k) for k in KEY_SPEC}}
    if observes_layout(expert):
        d["layout"] = _layout_hash(spec)
    return hashlib.sha1(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:12]


def library_path(spec, expert, cfg=BuildConfig(), root=None):
    return Path(root or LIB_DIR) / f"sweeps_box_{geometry_key(spec, expert, cfg)}.pt"


# ---- candidates and the build scenario (canonical box frame) ------------------------------------------------
def base_setup(side, base=None):
    """Trained set-up pose (x, z, yaw, hitch) in the canonical box frame, mirrored to `side` (+1 driver side)."""
    b = canonical_spec(base or yaml.safe_load(Path(BASE).read_text()))
    st = b["start"]
    x, z = st["tractor_rear_axle"]
    yaw, h = st["tractor_yaw"], st["hitch"]
    if (1 if x >= 0 else -1) != side:  # mirror across the box axis (x -> -x): yaw -> -yaw, hitch -> -hitch
        x, yaw, h = -x, _wrap(-yaw), -h
    return x, z, yaw, h


def candidates(side, cfg=BuildConfig(), base=None):
    """(K, 4) box-frame handoff candidates: the set-up pose x scales (row 0 = x1), then the grid around it."""
    x0, z0, yaw0, h0 = base_setup(side, base)
    rows = [[x0, z0, yaw0, h0]] + [[x0 * s, z0 * s, yaw0, h0] for s in cfg.scales if s != 1.0]
    n_x, n_z = int(cfg.span_x // cfg.step), int(cfg.span_z // cfg.step)
    for i in range(-n_x, n_x + 1):
        for j in range(-n_z, n_z + 1):
            for y in cfg.yaws_deg:
                if i == 0 and j == 0 and y == 0:
                    continue
                rows.append([x0 + i * cfg.step, z0 + j * cfg.step, _wrap(yaw0 + math.radians(y)), 0.0])
    return torch.tensor(rows, dtype=torch.float32)


def build_spec(spec, poses, pad=30.0, layout=False):
    """Canonical-frame spec for the rollouts: no obstacles, a yard `pad` m beyond every candidate and the box.
    layout=True (an expert that observes the yard and obstacles): keep the spec's own yard and obstacles, so the
    expert sees the real layout features (obstacle contact is an encroachment, not the end of a rollout; the yard
    and the obstacle clearance are still applied at query time)."""
    c = canonical_spec(spec)
    if layout:
        c["world_origin"] = {"x": None, "z": None, "yaw": None}
        c["name"] = f"sweeps_layout_{c.get('name', 'scenario')}"
        return c
    c["obstacles"] = []
    xs = poses[:, 0].tolist() + [-spec["box"]["width"], spec["box"]["width"]]
    zs = poses[:, 1].tolist() + [-spec["box"]["depth"] - 5.0, 5.0]
    lo_x, hi_x, lo_z, hi_z = min(xs) - pad, max(xs) + pad, min(zs) - pad, max(zs) + pad
    c["yard"] = {"polygon": [[lo_x, lo_z], [hi_x, lo_z], [hi_x, hi_z], [lo_x, hi_z]]}
    c["world_origin"] = {"x": None, "z": None, "yaw": None}
    c["name"] = f"sweeps_box_{c.get('name', 'scenario')}"
    return c


def build_grid(poses, spec, res):
    pts = torch.cat([poses[:, :2], torch.tensor([[-spec["box"]["width"], -spec["box"]["depth"] - 4.0],
                                                 [spec["box"]["width"], 4.0]])])
    return Grid.around(pts, pad=27.0, res=res)


def arrival_noise(n, gen, pos=1.0, hitch=0.28, couple=0.7, yaw=0.08):
    """Same distribution as rl.expert.anywhere.arrival_noise (handoff errors of the route tracker)."""
    u = 2 * torch.rand(n, 4, generator=gen) - 1
    h = hitch * u[:, 3]
    return torch.stack([pos * u[:, 0], pos * u[:, 1], -couple * h + yaw * u[:, 2], h], -1)


# ---- rollouts (one worker job) -------------------------------------------------------------------------------
def _rollout_job(job):
    """Run the expert from `starts`; returns (success (n,) bool, [cells int32 of each successful rollout])."""
    spec, expert, starts, grid_d, seed, max_time_s = job
    torch.set_num_threads(1)
    from rl.adapter import DockAdapter
    from rl.expert.evaluate import policy_from, scenario_ranges
    grid = Grid(**grid_d)
    starts = torch.tensor(starts, dtype=torch.float32)
    B = starts.shape[0]
    ad = DockAdapter(B, rigs=True, ranges=scenario_ranges(spec), speed="human", scenario=copy.deepcopy(spec),
                     seed=seed)
    policy = policy_from(expert)
    env = ad.env
    env.auto_reset = False
    ad.reset()
    c1 = env.sc.spec["checkpoints"]["C1"]
    if observes_layout(expert):
        # a slot-shape expert never saw "C1 already crossed" at a set-up pose (its next_is_c1 flag drives its
        # approach; in a tight yard v3 docks 0.19 with it vs 1.0 without); candidates differ from the spec start
        # heading by <= 20 deg (BuildConfig.yaws_deg), so ask for the swing less that much
        c1["min_yaw_change"] = max(0.1, c1["min_yaw_change"] - math.radians(20.0))
    else:
        c1["min_yaw_change"] = -10.0  # crossed at once (as anywhere.sweep_rollouts)
    env.state = starts.clone()
    env.human.start = starts[:, :2].clone()
    env._snapshot(torch.ones(B, dtype=torch.bool), torch.zeros_like(env.gear))
    obs = ad._cat(env._obs())
    cells = torch.zeros(B, grid.nx * grid.nz, dtype=torch.bool)
    rows = torch.arange(B)
    spacing = min(0.25, grid.res / 2)

    def mark(active, interior=False):
        if not bool(active.any()):
            return
        r = env.sc.rects(env.state, env.params)[active]
        pts = footprint_points(r, spacing, interior).reshape(r.shape[0], -1, 2)
        idx = grid.index(pts)
        b = rows[active][:, None].expand_as(idx)
        good = idx >= 0
        cells[b[good], idx[good]] = True

    done = torch.zeros(B, dtype=torch.bool)
    success = torch.zeros(B, dtype=torch.bool)
    limit = env.sc.spec["failure"]["time_limit_s"]
    steps = int(min(max_time_s or limit, limit) / env.dt) + 1
    with torch.no_grad():
        mark(~done, True)
        for step in range(steps):
            s = ad.step(policy(ad, obs).reshape(B, 1))
            fin = (s.terminated | s.truncated) & ~done
            success |= fin & ad.last_info["success"].bool()
            mark(~done, step % 10 == 0)
            done |= fin
            obs = s.obs
            if bool(done.all()):
                break
    return success.tolist(), {i: torch.nonzero(cells[i]).flatten().int() for i in torch.nonzero(success).flatten().tolist()}


@dataclass
class BoxLibrary:
    """Sweeps in the canonical box frame (see the module docstring)."""
    poses: torch.Tensor      # (K, 4) canonical box frame
    success: torch.Tensor    # (K,)
    cells: list              # K int32 tensors of flat indices into grid
    grid: Grid
    meta: dict = field(default_factory=dict)

    def save(self, path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(path).with_suffix(".tmp")
        torch.save({"poses": self.poses, "success": self.success, "cells": self.cells, "grid": vars(self.grid),
                    "meta": self.meta}, tmp)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path):
        d = torch.load(path, weights_only=False)
        return cls(d["poses"], d["success"], d["cells"], Grid(**d["grid"]), d["meta"])


def build(spec, expert, cfg=BuildConfig(), workers=None, show=print):
    """Simulate the expert from every box-frame candidate (in parallel processes) -> BoxLibrary."""
    import multiprocessing as mp
    side = side_of(spec)
    poses = candidates(side, cfg)
    bspec = build_spec(spec, poses, layout=observes_layout(expert))
    grid = build_grid(poses, spec, cfg.res)
    gen = torch.Generator().manual_seed(cfg.seed)
    starts = poses.repeat_interleave(cfg.rollouts, 0)
    nz = arrival_noise(starts.shape[0], gen, *cfg.noise)
    nz[::cfg.rollouts] = 0  # one rollout per candidate exactly at the candidate
    starts = torch.cat([starts + nz, torch.zeros(starts.shape[0], 2)], 1)
    n = starts.shape[0]
    workers = workers or os.cpu_count() or 1
    chunk = max(16, min(cfg.chunk, math.ceil(n / workers)))
    jobs = [(bspec, str(expert), starts[a:a + chunk].tolist(), vars(grid), cfg.seed + a, cfg.max_time_s)
            for a in range(0, n, chunk)]
    show(f"sweep library: building {poses.shape[0]} candidates x {cfg.rollouts} rollouts = {n} expert dockings "
         f"on {min(workers, len(jobs))} processes (box {spec['box']['width']:g} x {spec['box']['depth']:g} m, "
         f"side {'driver' if side > 0 else 'blind'}, expert {Path(str(expert)).name})")
    t0 = time.time()
    succ = torch.zeros(n, dtype=torch.bool)
    union = [torch.zeros(grid.nx * grid.nz, dtype=torch.bool) for _ in range(poses.shape[0])]
    done = 0
    with mp.get_context("spawn").Pool(min(workers, len(jobs))) as pool:
        for a, (ok, cells) in zip(range(0, n, chunk), pool.imap(_rollout_job, jobs)):
            succ[a:a + len(ok)] = torch.tensor(ok)
            for i, c in cells.items():
                union[(a + i) // cfg.rollouts][c.long()] = True
            done += len(ok)
            if done == n or (done // chunk) % max(1, len(jobs) // 8) == 0:
                show(f"  {done}/{n} dockings, {time.time() - t0:.0f} s")
    dt = time.time() - t0
    success = succ.float().reshape(-1, cfg.rollouts).mean(1)
    lib = BoxLibrary(poses, success, [torch.nonzero(u).flatten().int() for u in union], grid,
                     {"key": geometry_key(spec, expert, cfg), "expert": str(expert), "side": side,
                      "box": [spec["box"]["width"], spec["box"]["depth"]], "cfg": asdict(cfg), "build_s": round(dt, 1),
                      "workers": min(workers, len(jobs)), "built": time.strftime("%Y-%m-%dT%H:%M:%S"),
                      "from_scenario": spec.get("name")})
    show(f"sweep library built in {dt:.0f} s: {poses.shape[0]} candidates, "
         f"{int((success >= 0.95).sum())} with success >= 0.95 (set-up pose {float(success[0]):.2f})")
    return lib


def library(spec, expert, cfg=BuildConfig(), root=None, build_missing=True, rebuild=False, workers=None,
            show=print):
    """The cached box-frame library for this slot geometry; built (and saved) on demand. None if missing and
    build_missing is False."""
    path = library_path(spec, expert, cfg, root)
    if path.exists() and not rebuild:
        lib = BoxLibrary.load(path)
        show(f"sweep library: cached {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path} "
             f"(built in {lib.meta.get('build_s', '?')} s on {lib.meta.get('built', '?')})")
        return lib
    if not build_missing:
        return None
    lib = build(spec, expert, cfg, workers, show)
    lib.save(path)
    show(f"  saved {path}")
    return lib


# ---- query: this spec's scenario frame --------------------------------------------------------------------
@dataclass
class FrameGrid(Grid):
    """A box-frame Grid whose centres() come out in a spec's scenario frame."""
    ox: float = 0.0
    oz: float = 0.0
    rx: float = 1.0
    rz: float = 0.0
    ix: float = 0.0
    iz: float = -1.0

    def centres(self, idx):
        c = Grid.centres(Grid(self.x0, self.z0, self.res, self.nx, self.nz), idx)
        u, d = c[..., 0], -c[..., 1]  # canonical (x, z) = (u, -depth)
        return torch.stack((self.ox + u * self.rx + d * self.ix, self.oz + u * self.rz + d * self.iz), -1)


def lane_mask(g, lane):
    """(cells,) bool: grid cells (box-frame grid g) in the slot lane, lane = (half width, depth end) or None."""
    n = g.nx * g.nz
    if not lane:
        return torch.zeros(n, dtype=torch.bool)
    c = Grid.centres(Grid(g.x0, g.z0, g.res, g.nx, g.nz), torch.arange(n))
    u, d = c[:, 0], -c[:, 1]
    return (u.abs() <= lane[0]) & (d >= 0.0) & (d <= lane[1])


class FrameSweeps(Sweeps):
    """lofisim.route.Sweeps in a spec's scenario frame; clearance from a per-cell distance field (fast). Cells in
    the slot lane (meta['lane']: box-frame half width, depth end) are not checked (see the module docstring)."""

    def lane_mask(self):
        return lane_mask(self.grid, self.meta.get("lane"))

    def clearance(self, sc):
        out = torch.full((len(self.cells),), float("inf"))
        if not sc.has_obstacles:
            return out
        used = [c.long() for c in self.cells if c.numel()]
        if not used:
            return out
        allc = torch.unique(torch.cat(used))
        allc = allc[~self.lane_mask()[allc]]
        dist = torch.full((self.grid.nx * self.grid.nz,), float("inf"))
        for a in range(0, allc.numel(), 20000):
            part = allc[a:a + 20000]
            dist[part] = obstacle_distance(sc, self.grid.centres(part))
        for k, c in enumerate(self.cells):
            if c.numel():
                out[k] = float(dist[c.long()].min()) - self.grid.res * 0.7072
        return out


def for_spec(lib: BoxLibrary, spec, start_tol=(0.3, 0.035), lane_end=3.0, yard_tol=0.0):
    """The library as a lofisim.route.Sweeps in spec's scenario frame: candidates leaving the yard get success 0,
    the candidate at the spec's start (if any) is row 0. meta['yard_rejected'] counts the yard rejections.
    yard_tol: m a swept cell centre may lie outside the yard polygon (a drivable-region outline is a 1 m raster
    contour; deploy.auto --yard-tol, default 1.0 there)."""
    bf = BoxFrame(spec["box"])
    g = lib.grid
    grid = FrameGrid(g.x0, g.z0, g.res, g.nx, g.nz, bf.o[0], bf.o[1], bf.right[0], bf.right[1], bf.into[0],
                     bf.into[1])
    u, d = lib.poses[:, 0], -lib.poses[:, 1]
    x = bf.o[0] + u * bf.right[0] + d * bf.into[0]
    z = bf.o[1] + u * bf.right[1] + d * bf.into[1]
    yaw = K.wrap(lib.poses[:, 2] + bf.yaw)
    poses = torch.stack([x, z, yaw, lib.poses[:, 3]], -1)
    success = lib.success.clone()
    # yard: every swept cell (centre) inside the yard polygon, except in the slot lane past the box
    lane = [spec["box"]["width"] / 2 + 0.3, spec["box"]["depth"] + lane_end]
    used = [c.long() for c in lib.cells if c.numel()]
    rejected = 0
    if used:
        allc = torch.unique(torch.cat(used))
        poly = torch.tensor(spec["yard"]["polygon"], dtype=torch.float32)
        inside = lane_mask(g, lane)
        pts = grid.centres(allc)
        if yard_tol > 0:
            ins = torch.cat([S.outside_distance(pts[a:a + 8000], poly) <= yard_tol for a in range(0, len(pts), 8000)])
        else:
            ins = S.in_polygon(pts, poly)
        inside[allc] |= ins
        for k, c in enumerate(lib.cells):
            if c.numel() and not bool(inside[c.long()].all()) and success[k] > 0:
                success[k] = 0.0
                rejected += 1
    order = list(range(poses.shape[0]))
    st = spec["start"]
    sx, sz = st["tractor_rear_axle"]
    dpos = torch.hypot(poses[:, 0] - sx, poses[:, 1] - sz)
    dyaw = K.wrap(poses[:, 2] - st["tractor_yaw"]).abs()
    near = torch.nonzero((dpos < start_tol[0]) & (dyaw < start_tol[1])).flatten()
    start_row = None
    if near.numel():
        start_row = int(near[torch.argmin(dpos[near])])
        order.remove(start_row)
        order.insert(0, start_row)
    idx = torch.tensor(order)
    return FrameSweeps(poses[idx], success[idx], [lib.cells[i] for i in order], grid,
                       {**lib.meta, "yard_rejected": rejected, "start_row": start_row, "frame": spec.get("name"),
                        "lane": lane})


def subset(sw: Sweeps, idx):
    """The candidates idx (list of rows of sw) as a new Sweeps of the same class (row order as idx)."""
    idx = [int(i) for i in idx]
    return type(sw)(sw.poses[idx], sw.success[idx], [sw.cells[i] for i in idx], sw.grid, dict(sw.meta))


def near_trained(sw: Sweeps, trained, pos=7.0, yaw=0.2):
    """Rows of sw within pos m and yaw rad of the trained set-up pose (x, z, yaw): the expert transfers best from
    poses close to where it was trained (the lofisim success of a far candidate need not hold in ATS)."""
    d = torch.hypot(sw.poses[:, 0] - trained[0], sw.poses[:, 1] - trained[1])
    dy = K.wrap(sw.poses[:, 2] - trained[2]).abs()
    return torch.nonzero((d <= pos) & (dy <= yaw)).flatten().tolist()


def nominal_params(spec):
    """Rig params as the deploy runners use them (deploy.dock.DockObs: nominal ranges of the spec rig)."""
    from .env import DockEnv
    from .kinematics import ParamRanges
    env = DockEnv(1, scenario=spec, ranges=ParamRanges.nominal(spec["rig"]), auto_reset=False)
    return env.params, env.sc


def clear_handoffs(sw: Sweeps, sc, sweep_margin=0.5, min_success=0.95):
    """Indices (into sw.poses) of candidates the expert docks from reliably whose sweep clears every obstacle."""
    clr = sw.clearance(sc)
    ok = (clr > sweep_margin) & (sw.success >= min_success)
    return torch.nonzero(ok).flatten(), clr


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m lofisim.sweeps", description=__doc__.split("\n\n")[0])
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--expert", default=None, help="default: deploy.auto's default expert")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--rollouts", type=int, default=BuildConfig.rollouts)
    a = ap.parse_args(argv)
    spec = yaml.safe_load(Path(a.scenario).read_text())
    if a.expert is None:
        from deploy.auto import default_expert
        a.expert = str(default_expert())
    cfg = BuildConfig(rollouts=a.rollouts)
    lib = library(spec, a.expert, cfg, rebuild=a.rebuild, workers=a.workers)
    sw = for_spec(lib, spec)
    sc = S.load_scenario(spec)
    ok, _ = clear_handoffs(sw, sc)
    print(f"{spec['name']}: {int((sw.success >= 0.95).sum())} reliable candidates inside the yard "
          f"({sw.meta['yard_rejected']} leave it), {ok.numel()} also clear of the {len(S.obstacles_of(spec))} "
          f"obstacles; spec start {'is' if sw.meta['start_row'] is not None else 'is not'} a candidate")
    return 0


if __name__ == "__main__":
    sys.exit(main())
