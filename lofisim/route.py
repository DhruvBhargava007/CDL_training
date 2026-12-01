"""Dock from anywhere, part 1: a route from any pose to the expert's handoff pose, and a tracker that drives it.

Planner: hybrid A* over (x, z, tractor yaw, hitch) with forward and reverse motion primitives integrated by the
lofisim kinematics (steering ramps at the rig's steer rate, so routes are drivable). Every substep is checked
against the yard line, the box lines and the cones (footprints grown by `margin`). Reverse primitives are
short and keep |hitch| small (only to back away from a wall or the box); the cost prefers forward travel, few
direction changes and calm steering. The goal is the handoff pose (by default the spec's start, where the
expert was trained), reached driving forward with the trailer nearly straight.

Tracker (batched): forward legs = pure pursuit on the tractor rear axle; reverse legs = pure pursuit on the
trailer axle turned into a desired hitch, then steering from the inverted hitch equation (as lofisim.planner).
The direction for each leg is handed to the env's gear logic; a leg ends a coasting distance before its cusp.

Static obstacles (spec `obstacles`, see lofisim.scenario) are avoided automatically: blocked() goes through
S.encroachment, which counts obstacle contact. RouteConfig.time_cap bounds the planning time, and a goal whose
pose or lined-up approach is blocked is rejected before any search (Planner.last_status says why).

Obstacles near the slot: the expert (which does not observe obstacles) backs in along a fairly fixed sweep from
its handoff pose. Sweeps holds, for a library of candidate handoff poses, the grid cells the rig covered in
simulated expert dockings (built by `python -m rl.expert.anywhere --build-sweeps`); plan_docking() picks the
cheapest candidate whose sweep stays clear of every obstacle and routes to it.
"""
import heapq
import math
import time
from dataclasses import dataclass, fields
from pathlib import Path

import torch

from . import kinematics as K
from . import scenario as S

# path columns
PX, PZ, PYAW, PHITCH, PSTEER, PDIR, PS = range(7)


@dataclass
class RouteConfig:
    ds: float = 2.0                 # m of travel per primitive
    sub: int = 8                    # integration / collision substeps per primitive
    fwd_steers: tuple = (-1.0, -0.6, -0.3, 0.0, 0.3, 0.6, 1.0)
    rev_steers: tuple = (-0.3, -0.1, 0.0, 0.1, 0.3)
    rev_max_hitch: float = 0.35     # rad, reverse primitives stay inside this
    max_hitch: float = 1.0          # rad, any primitive
    xy_res: float = 1.0
    yaw_res: float = math.radians(7.5)
    hitch_res: float = math.radians(10.0)
    w_rev: float = 2.5              # cost per m reversing (forward = 1)
    w_switch: float = 10.0          # per direction change
    w_steer: float = 1.0            # per unit change of the steering target
    heur_radius: float = 8.0        # m, Dubins radius of the heuristic (tractor minimum ~6.7 m)
    heur_hitch: float = 5.0         # m per rad of hitch in the heuristic
    heur_w: float = 2.0             # weighted A*
    margin: float = 0.4             # m, footprints grown on every side for the collision check
    goal_pos: float = 1.0           # expert docks ~100% within 1 m / 3 deg of its start (rl.expert.anywhere notes)
    goal_yaw: float = 0.07
    goal_hitch: float = 0.09
    approach_len: float = 20.0      # m: a pose lined up this far before the handoff point counts as arrived
    approach_lat: float = 0.4
    approach_yaw: float = 0.05
    approach_hitch: float = 0.12
    batch: int = 48                 # nodes expanded together
    max_nodes: int = 400000
    creep: float = 1.0              # m/s, only to turn the steer rate into rad per metre
    time_cap: float = None          # s of planning before giving up (None: no cap, only max_nodes)
    min_free_approach: float = 2.5  # m: a goal whose free lined-up approach is shorter is rejected at once
    final_run: float = 0.0          # m: the search aims this far before the handoff on its heading line and the path
    #                                 ends with a straight forward run of this length (calmer yaw/hitch at handoff)
    auto_final_run: float = 6.0     # plan(final_run="auto"): try this straight finish first...
    auto_nodes: int = 20000         # ...within this many search nodes (and auto_time s, at most auto_share of the
    auto_time: float = 4.0          #    deadline), then without it
    auto_share: float = 0.3
    auto_min_deadline: float = 6.0  # s: with a shorter deadline "auto" plans without the straight finish
    obstacle_margin: float = None   # m: footprints keep this from obstacles (None: `margin`, like everything else;
    #                                 rl.expert.anywhere uses 0.8)
    finish_reverse: bool = False    # end with a straight REVERSE run along the goal heading (e.g. back to a C2 pose
    #                                 half in the box); approach_len is then capped at reverse_approach_len
    reverse_approach_len: float = 10.0
    coarse_nodes: int = None        # node budget of the coarse pass (None: coarse_time only)
    final_steer: float = None       # rad: with final_run, optionally require |steer| below this at the target
    grid_heuristic: bool = None     # 2D obstacle-aware distance in the heuristic; None = only with obstacles
    grid_res: float = 0.5
    coarse_first: bool = True       # try a coarse search grid first (fast; 128/128 vs 127/128 routes), then fine
    coarse_time: float = 6.0        # s budget of the coarse pass
    coarse_xy_res: float = 2.0
    coarse_yaw_res: float = math.radians(15.0)
    coarse_hitch_res: float = math.radians(20.0)


def _m2pi(a):
    return torch.remainder(a, 2 * math.pi)


def dubins_length(p0, p1, R):
    """Shortest forward-only (Dubins) path length between poses (N, 3) = x, z, yaw (lofisim yaw) for radius R.
    Lofisim's frame is mirrored relative to the maths frame; Dubins lengths are mirror-invariant."""
    th0, th1 = -math.pi / 2 - p0[:, 2], -math.pi / 2 - p1[:, 2]  # heading in the maths frame: (cos, sin) = fwd
    dx, dy = p1[:, 0] - p0[:, 0], p1[:, 1] - p0[:, 1]
    d = torch.hypot(dx, dy) / R
    phi = torch.atan2(dy, dx)
    a, b = _m2pi(th0 - phi), _m2pi(th1 - phi)
    sa, sb, ca, cb, cab = a.sin(), b.sin(), a.cos(), b.cos(), torch.cos(a - b)
    inf = torch.full_like(d, float("inf"))
    out = []
    # LSL
    p2 = 2 + d * d - 2 * cab + 2 * d * (sa - sb)
    t1 = torch.atan2(cb - ca, d + sa - sb)
    out.append(torch.where(p2 >= 0, _m2pi(-a + t1) + p2.clamp(min=0).sqrt() + _m2pi(b - t1), inf))
    # RSR
    p2 = 2 + d * d - 2 * cab + 2 * d * (sb - sa)
    t1 = torch.atan2(ca - cb, d - sa + sb)
    out.append(torch.where(p2 >= 0, _m2pi(a - t1) + p2.clamp(min=0).sqrt() + _m2pi(-b + t1), inf))
    # LSR
    p2 = -2 + d * d + 2 * cab + 2 * d * (sa + sb)
    p = p2.clamp(min=0).sqrt()
    t2 = torch.atan2(-ca - cb, d + sa + sb) - torch.atan2(torch.full_like(p, -2.0), p)
    out.append(torch.where(p2 >= 0, _m2pi(-a + t2) + p + _m2pi(-b + t2), inf))
    # RSL
    p2 = d * d - 2 + 2 * cab - 2 * d * (sa + sb)
    p = p2.clamp(min=0).sqrt()
    t2 = torch.atan2(ca + cb, d - sa - sb) - torch.atan2(torch.full_like(p, 2.0), p)
    out.append(torch.where(p2 >= 0, _m2pi(a - t2) + p + _m2pi(b - t2), inf))
    # RLR
    tmp = (6 - d * d + 2 * cab + 2 * d * (sa - sb)) / 8
    p = _m2pi(2 * math.pi - torch.acos(tmp.clamp(-1, 1)))
    t = _m2pi(a - torch.atan2(ca - cb, d - sa + sb) + p / 2)
    out.append(torch.where(tmp.abs() <= 1, t + p + _m2pi(a - b - t + p), inf))
    # LRL
    tmp = (6 - d * d + 2 * cab + 2 * d * (sb - sa)) / 8
    p = _m2pi(2 * math.pi - torch.acos(tmp.clamp(-1, 1)))
    t = _m2pi(-a + torch.atan2(-ca + cb, d + sa - sb) + p / 2)
    out.append(torch.where(tmp.abs() <= 1, t + p + _m2pi(b - a - t + p), inf))
    return torch.stack(out, -1).amin(-1) * R


def handoff_pose(spec):
    st = spec["start"]
    x, z = st["tractor_rear_axle"]
    return torch.tensor([x, z, st["tractor_yaw"], st["hitch"]])


def _expand(p, n):
    return K.Params(**{f.name: getattr(p, f.name).reshape(-1)[:1].expand(n) for f in fields(p)})


def _grown(sc, pose, p, margin):
    st = torch.cat([pose, pose.new_zeros(pose.shape[0], 2)], 1)
    r = sc.rects(st, _expand(p, pose.shape[0])).clone()
    r[..., 3:5] += margin[:, None, None] if torch.is_tensor(margin) and margin.dim() else margin
    return r


def blocked(sc, pose, p, margin):
    """pose (N, 4) -> (N,) bool: grown footprint over the yard line or a box line, or touching a cone or an
    obstacle. margin: float, or (N,) tensor per pose."""
    return S.encroachment(sc, _grown(sc, pose, p, margin))


def contacts(sc, pose, p, margin):
    """pose (N, 4) -> (N, C) bool per collision element: [outside the yard, each cone, each box line (3), each
    obstacle circle, each obstacle rect]. contacts(...).any(-1) == blocked(...)."""
    r = _grown(sc, pose, p, margin)
    cols = [S.outside_yard(sc, r)[:, None]]
    if sc.cones.shape[0]:
        cols.append((S.point_rect_distance(sc.cones.to(r), r) - sc.cone_radius < 0).any(-2))
    cols.append(S.rect_segment_overlap(r, S.box_lines(sc).to(r)).any(-2))
    c = sc.obstacle_circles.to(r)
    if c.shape[-2]:
        cols.append((S.point_rect_distance(c[:, :2], r) - c[:, 2] < 0).any(-2))
    o = sc.obstacle_rects.to(r)
    if o.shape[-2]:
        cols.append((S.rect_rect_clearance(r, o) < 0).any(-2))
    return torch.cat(cols, -1)


class Planner:
    def __init__(self, sc, params, cfg=None, goal=None, cost_to_go=None, guide=None):
        """cost_to_go: optional precomputed 2D distance-to-goal grid for the heuristic, (dist (nz, nx) tensor,
        (x0, z0, res, nx, nz)), inf = unreachable (replaces the planner's own grid, which is skipped). guide:
        optional (M, 2) polyline ending at the goal (e.g. a road corridor); the heuristic then also uses the
        distance along it. For large concave yards pass cfg.grid_heuristic=False to skip the own grid."""
        cfg = RouteConfig() if cfg is None else cfg
        self.sc, self.cfg = sc, cfg
        self.p = params
        self.goal = (handoff_pose(sc.spec) if goal is None else torch.as_tensor(goal, dtype=torch.float32))
        self._set_final(cfg.final_run)
        self._node_cap = None
        self._res = (cfg.xy_res, cfg.yaw_res, cfg.hitch_res)
        prims = [(1.0, s) for s in cfg.fwd_steers] + [(-1.0, s) for s in cfg.rev_steers]
        self.prim_v = torch.tensor([v for v, _ in prims])
        self.prim_s = torch.tensor([s for _, s in prims])
        self.L1, self.h, self.L2 = (float(getattr(params, k).reshape(-1)[0]) for k in ("L1", "hitch_offset", "L2"))
        self.max_steer = float(params.max_steer.reshape(-1)[0])
        self.rate_m = float(params.steer_rate.reshape(-1)[0]) / cfg.creep  # rad of road-wheel angle per metre
        self.last_status = None  # after plan(): ok | at_goal | goal_blocked | approach_blocked | start_blocked |
        #                          disconnected | timeout | cancelled | max_nodes | exhausted (search space
        #                          empty)
        self.last_nodes, self.last_time = 0, 0.0
        self.free_approach = None
        self.near = self.touch = None  # start contacts (see plan)
        use = cfg.grid_heuristic if cfg.grid_heuristic is not None else sc.has_obstacles
        self.dist2d = None
        self.guide = None
        if guide is not None:
            g = torch.as_tensor(guide, dtype=torch.float32)
            seg = torch.zeros(g.shape[0])
            seg[1:] = (g[1:] - g[:-1]).norm(dim=-1).cumsum(0)
            self.guide = (g, seg[-1] - seg)  # vertices, distance along the guide to its end
        if cost_to_go is not None:
            self.dist2d, self.grid_meta = cost_to_go[0], tuple(cost_to_go[1])
        elif use:
            self._build_grid()

    def _set_final(self, fr):
        """Aim the search fr m before the handoff on its heading line (the path then ends with a straight run)."""
        self.fr = 0.0 if self.cfg.finish_reverse else float(fr)
        self.target = self.goal.clone()
        self.target[:2] = self.goal[:2] - self.fr * K.fwd(self.goal[2])

    def goal_relax(self):
        """(C,) bool: collision elements within `margin` of the goal pose but not touching it (e.g. the cones beside
        a half-docked trailer). They are checked without margin everywhere, so a goal close to them stays
        reachable. None if there are none (the usual case)."""
        if not hasattr(self, "_relax"):
            m = self.cfg.margin
            near = contacts(self.sc, self.goal[None], self.p, m)[0]
            touch = contacts(self.sc, self.goal[None], self.p, 0.0)[0]
            r = near & ~touch
            self._relax = r if bool(r.any()) else None
        return self._relax

    def _blk(self, pose, margin):
        """blocked() plus the larger obstacle margin (cfg.obstacle_margin); goal_relax() elements without margin."""
        relax = self.goal_relax()
        if relax is None:
            out = blocked(self.sc, pose, self.p, margin)
        else:
            out = (contacts(self.sc, pose, self.p, margin) & ~relax |
                   contacts(self.sc, pose, self.p, 0.0) & relax).any(-1)
        om = self.cfg.obstacle_margin
        if self.sc.has_obstacles and om is not None:
            mm = torch.as_tensor(margin)
            extra = (om - mm).clamp(min=0) if mm.dim() else max(om - float(mm), 0.0)
            if (torch.as_tensor(extra) > 0).any():
                r = _grown(self.sc, pose, self.p, margin)
                out = out | (S.obstacle_clearance(self.sc, r) < extra)
        return out

    def _build_grid(self):
        """Dijkstra (8-connected) distance from the goal for the tractor rear-axle point, over cells where a disc
        of the radius the footprint is guaranteed to contain (min(rear overhang, half width), no margin) is free of
        obstacles, cones, box lines and the yard line. A relaxation: a start in another component has no route."""
        c, sc = self.cfg, self.sc
        t = sc.spec["rig"]["tractor"]
        rad = min(t["rear_overhang"], t["width"] / 2)
        lo, hi = sc.polygon.min(0).values, sc.polygon.max(0).values
        res = c.grid_res
        nx, nz = math.ceil(float(hi[0] - lo[0]) / res) + 1, math.ceil(float(hi[1] - lo[1]) / res) + 1
        xs = float(lo[0]) + res * torch.arange(nx, dtype=torch.float32)
        zs = float(lo[1]) + res * torch.arange(nz, dtype=torch.float32)
        pts = torch.stack(torch.meshgrid(xs, zs, indexing="xy"), -1).reshape(-1, 2)  # row-major in z
        free = S.in_polygon(pts, sc.polygon.float()) & (S.outside_distance(pts, sc.polygon.float()) == 0)
        # distance to the yard line
        a, b = sc.polygon.float(), sc.polygon.float().roll(-1, 0)
        segs = [torch.stack((a, b), 1), S.box_lines(sc).float()]
        seg = torch.cat(segs, 0)
        ab = seg[:, 1] - seg[:, 0]
        tt = (((pts[:, None] - seg[:, 0]) * ab).sum(-1) / (ab * ab).sum(-1).clamp(min=1e-12)).clamp(0, 1)
        dseg = (pts[:, None] - (seg[:, 0] + tt[..., None] * ab)).norm(dim=-1).amin(-1)
        free &= dseg > rad
        if sc.cones.shape[0]:
            free &= ((pts[:, None] - sc.cones.float()).norm(dim=-1).amin(-1) - sc.cone_radius) > rad
        if sc.has_obstacles:
            free &= obstacle_distance(sc, pts) > rad
        free = free.reshape(nz, nx)
        dist = torch.full((nz, nx), float("inf"))
        gi = round((float(self.target[0]) - float(lo[0])) / res)
        gj = round((float(self.target[1]) - float(lo[1])) / res)
        self.grid_meta = (float(lo[0]), float(lo[1]), res, nx, nz)
        self.dist2d = dist
        if not (0 <= gi < nx and 0 <= gj < nz) or not bool(free[gj, gi]):
            return
        fr = free.tolist()
        D = [[float("inf")] * nx for _ in range(nz)]
        D[gj][gi] = 0.0
        heap = [(0.0, gj, gi)]
        steps = [(-1, 0, res), (1, 0, res), (0, -1, res), (0, 1, res), (-1, -1, res * 1.4142), (-1, 1, res * 1.4142),
                 (1, -1, res * 1.4142), (1, 1, res * 1.4142)]
        while heap:
            d, j, i = heapq.heappop(heap)
            if d > D[j][i]:
                continue
            for dj, di, w in steps:
                jj, ii = j + dj, i + di
                if 0 <= jj < nz and 0 <= ii < nx and fr[jj][ii] and d + w < D[jj][ii]:
                    D[jj][ii] = d + w
                    heapq.heappush(heap, (d + w, jj, ii))
        self.dist2d = torch.tensor(D)

    def grid_distance(self, pose):
        """(N,) 2D obstacle-aware distance to the goal of the rear-axle point (inf if cut off; None if unused)."""
        if self.dist2d is None:
            return None
        x0, z0, res, nx, nz = self.grid_meta
        i = torch.round((pose[:, 0] - x0) / res).long().clamp(0, nx - 1)
        j = torch.round((pose[:, 1] - z0) / res).long().clamp(0, nz - 1)
        return self.dist2d[j, i]

    def approach_free(self):
        """Metres of the lined-up approach (straight line ending at the goal) that are collision free, measured
        back from the goal (0 if the goal pose itself is blocked)."""
        if self.free_approach is None:
            c, g = self.cfg, self.goal
            along = torch.arange(0.0, c.approach_len + 1e-6, 0.5)
            poses = g[None].repeat(along.shape[0], 1)
            sgn = -1.0 if c.finish_reverse else 1.0  # the approach line lies ahead of the goal for a reverse finish
            poses[:, :2] = g[:2] - sgn * along[:, None] * K.fwd(g[2])
            bad = self._blk(poses, c.margin)
            hit = torch.nonzero(bad).flatten()
            self.goal_bad = hit.numel() > 0 and int(hit[0]) == 0
            self.free_approach = float(c.approach_len if hit.numel() == 0 else
                                       (0.0 if self.goal_bad else along[int(hit[0]) - 1]))
        return self.free_approach

    def key(self, pose, d):
        xy, yr, hr = self._res
        yaw = math.remainder(float(pose[2]), 2 * math.pi)
        return (round(float(pose[0]) / xy), round(float(pose[1]) / xy), round(yaw / yr), round(float(pose[3]) / hr), d)

    def heuristic(self, pose):
        g, c = self.target, self.cfg
        if c.finish_reverse:  # forward to a pose lined up ahead of the goal, then back in; or back in directly
            run = min(6.0, c.reverse_approach_len)
            a_ = g.clone()
            a_[:2] = g[:2] + run * K.fwd(g[2])
            n = pose.shape[0]
            dub = dubins_length(pose[:, :3], a_[None, :3].expand(n, 3), c.heur_radius) + c.w_rev * run
            flip = pose[:, :3].clone()
            flip[:, 2] = flip[:, 2] + math.pi
            gf = g[:3].clone()
            gf[2] = gf[2] + math.pi
            dub = torch.minimum(dub, c.w_rev * dubins_length(flip, gf[None].expand(n, 3), c.heur_radius))
        else:
            dub = dubins_length(pose[:, :3], g[None, :3].expand(pose.shape[0], 3), c.heur_radius)
        gd = self.grid_distance(pose)
        if gd is not None:  # unreachable cells (finite cap so the search can still leave a start cell near a wall)
            dub = torch.maximum(dub, torch.where(torch.isfinite(gd), gd, torch.full_like(gd, 1e4)))
        if self.guide is not None:
            gv, rest = self.guide
            dd = (pose[:, None, :2] - gv).norm(dim=-1)
            dmin, k = dd.min(-1)
            dub = torch.maximum(dub, rest[k] + dmin)
        return c.heur_w * (dub + c.heur_hitch * pose[:, 3].abs())

    def at_goal(self, pose, goal=None):
        g, c = (self.target if goal is None else goal), self.cfg
        return (torch.hypot(pose[:, 0] - g[0], pose[:, 1] - g[1]) < c.goal_pos) & \
            (K.wrap(pose[:, 2] - g[2]).abs() < c.goal_yaw) & (K.wrap(pose[:, 3] - g[3]).abs() < c.goal_hitch)

    def on_approach(self, pose, steer=None):
        """(N,) bool: lined up on the handoff heading line, up to approach_len m before the handoff point, so a
        straight forward run ends at it. Returns (mask, distance to run)."""
        g, c = self.target, self.cfg
        d = pose[:, :2] - g[:2]
        f, lf = K.fwd(g[2]), K.left(g[2])
        along, lat = d @ f, d @ lf
        reach = c.approach_len if self.free_approach is None else self.free_approach - self.fr
        if c.finish_reverse:
            reach = min(reach, c.reverse_approach_len)
            ok = (along >= -0.3) & (along <= reach) & (lat.abs() < c.approach_lat) & \
                (K.wrap(pose[:, 2] - g[2]).abs() < c.approach_yaw) & (pose[:, 3].abs() < c.approach_hitch)
            return ok, along.clamp(min=0)
        ok = (along <= 0.3) & (along >= -reach) & (lat.abs() < c.approach_lat) & \
            (K.wrap(pose[:, 2] - g[2]).abs() < c.approach_yaw) & (pose[:, 3].abs() < c.approach_hitch)
        if steer is not None and self.fr > 0 and c.final_steer is not None:
            ok &= steer.abs() < c.final_steer  # optional: reach the target with the wheels (nearly) straight
        return ok, (-along).clamp(min=0)

    def finish(self, pose, steer, run, goal=None, v=None):
        """Straight run of `run` m from pose (4,), forward (or reverse with cfg.finish_reverse / v=-1):
        (trajectory (n, 5), ok = clear and at the goal)."""
        c = self.cfg
        v = (-1.0 if c.finish_reverse else 1.0) if v is None else v
        vv = torch.full((1,), float(v))
        n = max(math.ceil(run / (c.ds / c.sub)), 1)
        dt = run / n if run > 0 else 0.0
        step = self.rate_m * dt
        rows, ok = [], True
        p, s = pose[None].clone(), torch.tensor([steer])
        for _ in range(n):
            s1 = s + (0 - s).clamp(-step, step)
            p = K.rk4(p, vv, vv, s, s1, dt, self.L1, self.h, self.L2)
            p = torch.cat([p[:, :2], K.wrap(p[:, 2:4])], 1)
            s = s1
            rows.append(torch.cat([p[0], s]))
        traj = torch.stack(rows)
        ok = not bool(self._blk(traj[:, :4], c.margin).any()) and \
            bool(self.at_goal(traj[-1:, :4], goal)[0])
        return traj, ok

    def rollout(self, pose, steer, v, target, margin=None, ignore=None):
        """pose (N, 4), steer (N,) rad, v (N,) +-1, target (N,) rad -> trajectory (N, sub, 5) and valid (N,).
        margin: None (cfg.margin) or (N,) per row. ignore: None or (N,) bool, rows still escaping the start's
        contacts: elements within margin at the start (self.near) are checked without margin, and elements touched
        at the start (self.touch) not at all."""
        c = self.cfg
        margin = c.margin if margin is None else margin.repeat_interleave(c.sub)
        dt = c.ds / c.sub
        step = self.rate_m * dt
        traj, ok = [], torch.ones(pose.shape[0], dtype=torch.bool)
        for _ in range(c.sub):
            s1 = steer + (target - steer).clamp(-step, step)
            pose = K.rk4(pose, v, v, steer, s1, dt, self.L1, self.h, self.L2)
            pose = torch.cat([pose[:, :2], K.wrap(pose[:, 2:4])], 1)
            steer = s1
            lim = torch.where(v < 0, c.rev_max_hitch, c.max_hitch)
            ok &= pose[:, 3].abs() < lim
            traj.append(torch.cat([pose, steer[:, None]], 1))
        traj = torch.stack(traj, 1)
        flat = traj[:, :, :4].reshape(-1, 4)
        if ignore is None or self.near is None or not bool(ignore.any()):
            ok &= ~self._blk(flat, margin).reshape(-1, c.sub).any(1)
        else:
            full = contacts(self.sc, flat, self.p, margin)
            bare = contacts(self.sc, flat, self.p, 0.0)
            relax = self.goal_relax()
            if relax is not None:
                full = full & ~relax | bare & relax
            esc = full & ~self.near | bare & self.near & ~self.touch
            hit = torch.where(ignore.repeat_interleave(c.sub)[:, None], esc, full)
            ok &= ~hit.any(-1).reshape(-1, c.sub).any(1)
        return traj, ok

    @torch.no_grad()
    def plan(self, start, steer0=0.0, deadline_s=None, should_stop=None, final_run=None):
        """start (4,) = x, z, yaw, hitch. Returns a path tensor (N, 7) or None (no route found; last_status says
        why). deadline_s: seconds of planning from now (on top of cfg.time_cap); should_stop: callable polled once
        per expanded batch, True cancels (last_status "cancelled"). final_run: None (cfg.final_run), metres, or
        "auto": first cfg.auto_final_run m within cfg.auto_nodes nodes / cfg.auto_time s, then without."""
        if final_run == "auto":
            c = self.cfg
            t0 = time.monotonic()
            dl = deadline_s if deadline_s is not None else c.time_cap
            if dl is not None and dl < c.auto_min_deadline:  # too little time to try the straight finish first
                return self.plan(start, steer0, deadline_s, should_stop, 0.0)
            first = c.auto_time if dl is None else min(c.auto_time, c.auto_share * dl)
            self._node_cap = c.auto_nodes
            path = self.plan(start, steer0, first, should_stop, c.auto_final_run)
            self._node_cap = None
            if path is not None or self.last_status in ("cancelled", "at_goal", "goal_blocked", "disconnected",
                                                        "start_blocked"):
                self.last_time = time.monotonic() - t0
                return path
            rest = None if dl is None else max(dl - (time.monotonic() - t0), 0.01)
            path = self.plan(start, steer0, rest, should_stop, 0.0)
            self.final_ok = False if path is not None else None
            self.last_time = time.monotonic() - t0
            return path
        if final_run is not None and float(final_run) != self.fr:
            self._set_final(final_run)
            self.free_approach = None
            if self.dist2d is not None:
                self._build_grid()
        c = self.cfg
        t0 = time.monotonic()
        caps = [v for v in (c.time_cap, deadline_s) if v is not None]
        self._deadline = t0 + min(caps) if caps else None
        self._should_stop = should_stop
        self.last_nodes, self.last_time = 0, 0.0
        self.final_ok = None  # with final_run: True if the path ends with the straight finish
        start = torch.as_tensor(start, dtype=torch.float32).clone()
        if bool(self.at_goal(start[None], self.goal)[0]):
            self.last_status = "at_goal"
            return torch.tensor([[*start.tolist(), steer0, 1.0, 0.0]])
        free = self.approach_free()
        if getattr(self, "goal_bad", False):
            self.last_status = "goal_blocked"
            return None
        if free < c.min_free_approach + self.fr:
            self.last_status = "approach_blocked"
            return None
        if self.dist2d is not None:
            if not bool(torch.isfinite(self.dist2d).any()):
                self.last_status = "goal_blocked"
                return None
            x0, z0, res, _, _ = self.grid_meta
            i, j = round((float(start[0]) - x0) / res), round((float(start[1]) - z0) / res)
            near = self.dist2d[max(j - 1, 0):j + 2, max(i - 1, 0):i + 2]
            if near.numel() and not bool(torch.isfinite(near).any()):
                self.last_status = "disconnected"  # walled off from the goal even for a point robot
                return None
        # starting contacts: elements within margin of the start footprint are checked without margin, and elements
        # it already touches are ignored, until the footprint has once been clear of them by the full margin
        self.near = self.touch = None
        near = contacts(self.sc, start[None], self.p, c.margin)[0]
        if bool(near.any()):
            self.near, self.touch = near, contacts(self.sc, start[None], self.p, 0.0)[0]
        path = self._passes(start, steer0, t0)
        if path is None and self.fr > 0 and self._node_cap is None and self.last_status in ("max_nodes", "exhausted"):
            # no route ending with the straight finish: aim at the handoff itself with what time is left
            self.target = self.goal.clone()
            if self.dist2d is not None:
                self._build_grid()
            path = self._passes(start, steer0, time.monotonic())
            self.final_ok = False if path is not None else None
        elif path is not None and self.fr > 0:
            path = self._append_final(path)
        self.last_time = time.monotonic() - t0
        return path

    def _passes(self, start, steer0, t0):
        """Coarse pass (cfg.coarse_first, at most coarse_time s) then the fine pass, within the deadline."""
        c = self.cfg
        path = None
        if c.coarse_first:
            self._res = (c.coarse_xy_res, c.coarse_yaw_res, c.coarse_hitch_res)
            dl, cap = self._deadline, self._node_cap
            self._deadline = t0 + c.coarse_time if dl is None else min(dl, t0 + c.coarse_time)
            if c.coarse_nodes is not None:
                self._node_cap = c.coarse_nodes if cap is None else min(cap, c.coarse_nodes)
            path = self._search(start, steer0, t0)
            self._deadline, self._node_cap = dl, cap
            self._res = (c.xy_res, c.yaw_res, c.hitch_res)
            if path is None and self.last_status == "cancelled":
                return None
        if path is None and (self._deadline is None or time.monotonic() < self._deadline):
            path = self._search(start, steer0, t0)
        return path

    def _append_final(self, path):
        """Straight forward run from the end of the searched path to the handoff (self.fr m)."""
        end, c = path[-1], self.cfg
        g = self.goal
        tail = None
        for cand in (self.finish(end[:4], float(end[PSTEER]), self.fr, g, v=1.0)[0],
                     self._line_run(end[:4], float(end[PSTEER]), self.fr)):
            last = cand[-1]
            if not bool(self._blk(cand[:, :4], c.margin).any()) and \
                    float(torch.hypot(last[0] - g[0], last[1] - g[1])) < c.goal_pos + self.fr * c.goal_yaw and \
                    abs(float(K.wrap(last[2] - g[2]))) < c.goal_yaw and abs(float(K.wrap(last[3] - g[3]))) < c.goal_hitch:
                tail = cand
                break
        self.final_ok = tail is not None
        if tail is None:  # keep the route without the straight finish (handoff less calm, still valid)
            return path
        rows = torch.cat([tail, torch.ones(tail.shape[0], 1)], 1)
        rows = torch.cat([rows, torch.zeros(tail.shape[0], 1)], 1)
        out = torch.cat([path, rows], 0)
        ds = torch.hypot(out[1:, 0] - out[:-1, 0], out[1:, 1] - out[:-1, 1])
        out[1:, PS] = ds.cumsum(0)
        out[0, PS] = 0.0
        return out

    def _line_run(self, pose, steer, run, look=4.0):
        """Forward run of `run` m from pose (4,) steering onto the handoff heading line (pure pursuit on the
        tractor rear axle, steer-rate limited): the path ends lined up even if it starts slightly off or with
        the wheels turned. Returns (n, 5)."""
        c, g = self.cfg, self.goal
        n = max(math.ceil(run / (c.ds / c.sub)), 1)
        dt = run / n
        step = self.rate_m * dt
        f, lf = K.fwd(g[2]), K.left(g[2])
        p, s, rows = pose[None].clone(), torch.tensor([steer]), []
        for _ in range(n):
            d = p[0, :2] - g[:2]
            tgt = g[:2] + (float(d @ f) + look) * f
            dv = tgt - p[0, :2]
            alpha = torch.atan2((dv * K.left(p[0, 2])).sum(), (dv * K.fwd(p[0, 2])).sum())
            want = torch.atan(2 * self.L1 * torch.sin(alpha) / dv.norm().clamp(min=1.0)).clamp(-self.max_steer,
                                                                                               self.max_steer)
            s1 = s + (want - s).clamp(-step, step)
            p = K.rk4(p, torch.ones(1), torch.ones(1), s, s1, dt, self.L1, self.h, self.L2)
            p = torch.cat([p[:, :2], K.wrap(p[:, 2:4])], 1)
            s = s1
            rows.append(torch.cat([p[0], s]))
        del lf
        return torch.stack(rows)

    def _stop(self):
        if self._should_stop is not None and self._should_stop():
            self.last_status = "cancelled"
            return True
        if self._deadline is not None and time.monotonic() > self._deadline:
            self.last_status = "timeout"
            return True
        return False

    def _search(self, start, steer0, t0):
        c = self.cfg
        nodes_pose, nodes_steer, nodes_dir, nodes_tgt = [start.tolist()], [steer0], [0], [0.0]
        parent, g_cost, trajs = [-1], [0.0], [None]
        escaped = [self.near is None]
        heap = [(float(self.heuristic(start[None])[0]), 0)]
        closed = set()
        P = len(self.prim_v)
        self.last_status = "exhausted"
        cap = c.max_nodes if self._node_cap is None else min(c.max_nodes, self._node_cap)
        prim_v, prim_t = self.prim_v.tolist(), (self.prim_s * self.max_steer).tolist()
        while heap and len(nodes_pose) < cap:
            if self._stop():
                break
            batch = []
            while heap and len(batch) < c.batch:
                _, i = heapq.heappop(heap)
                k = self.key(nodes_pose[i], nodes_dir[i])
                if k in closed:
                    continue
                closed.add(k)
                batch.append(i)
            if not batch:
                break
            n = len(batch)
            pose = torch.tensor([nodes_pose[i] for i in batch]).repeat_interleave(P, 0)
            steer = torch.tensor([nodes_steer[i] for i in batch]).repeat_interleave(P)
            v = self.prim_v.repeat(n)
            tgt = self.prim_s.repeat(n) * self.max_steer
            ignore = None
            if self.near is not None:
                ignore = torch.tensor([not escaped[i] for i in batch]).repeat_interleave(P)
            traj, ok = self.rollout(pose, steer, v, tgt, None, ignore)
            end = traj[:, -1]
            line, run = self.on_approach(end[:, :4], end[:, 4])
            fdir = -1 if c.finish_reverse else 1
            goal = (ok & (v * fdir > 0) & line).tolist()
            h = self.heuristic(end[:, :4]).tolist()
            clear_now = None
            if ignore is not None and bool((ok & ignore).any()):
                clear_now = (~contacts(self.sc, end[:, :4], self.p, c.margin)[:, self.near].any(-1)).tolist()
            end_l, run_l = end.tolist(), run.tolist()
            for j in torch.nonzero(ok).flatten().tolist():
                i = batch[j // P]
                d = int(prim_v[j % P])
                tj = prim_t[j % P]
                g = g_cost[i] + c.ds * (1.0 if d > 0 else c.w_rev) + \
                    (c.w_switch if nodes_dir[i] not in (0, d) else 0.0) + \
                    c.w_steer * abs(tj - nodes_tgt[i]) / self.max_steer
                nid = len(nodes_pose)
                e = end_l[j]
                nodes_pose.append(e[:4])
                nodes_steer.append(e[4])
                nodes_dir.append(d)
                nodes_tgt.append(tj)
                parent.append(i)
                escaped.append(escaped[i] or clear_now is None or clear_now[j])
                g_cost.append(g)
                trajs.append(traj[j])
                if goal[j]:
                    tail, fine = self.finish(end[j, :4], e[4], run_l[j])
                    if fine:
                        fid = len(nodes_pose)
                        nodes_pose.append(tail[-1, :4].tolist())
                        nodes_steer.append(float(tail[-1, 4]))
                        nodes_dir.append(fdir)
                        nodes_tgt.append(0.0)
                        parent.append(nid)
                        escaped.append(True)
                        g_cost.append(g + run_l[j])
                        trajs.append(tail)
                        self.last_status, self.last_nodes = "ok", len(nodes_pose)
                        return self._path(fid, parent, trajs, nodes_dir, start, steer0)
                heapq.heappush(heap, (g + h[j], nid))
        if len(nodes_pose) >= cap:
            self.last_status = "max_nodes"
        self.last_nodes = len(nodes_pose)
        return None

    def _path(self, nid, parent, trajs, dirs, start, steer0):
        chain = []
        while nid > 0:
            chain.append(nid)
            nid = parent[nid]
        rows = [torch.tensor([*start.tolist(), steer0, float(dirs[chain[-1]])])]
        for i in reversed(chain):
            t = trajs[i]
            rows.append(torch.cat([t, torch.full((t.shape[0], 1), float(dirs[i]))], 1))
        path = torch.cat([r.reshape(-1, 6) for r in rows], 0)
        ds = torch.zeros(path.shape[0])
        ds[1:] = torch.hypot(path[1:, 0] - path[:-1, 0], path[1:, 1] - path[:-1, 1])
        return torch.cat([path, ds.cumsum(0)[:, None]], 1)


def legs(path):
    """List of (start_row, end_row_inclusive, dir) for the runs of constant direction (row 0 takes row 1's)."""
    d = [int(v) for v in path[:, PDIR].tolist()]
    n = len(d)
    if n > 1:
        d[0] = d[1]
    out, s, cur = [], 0, d[0]
    for i in range(1, n):
        if d[i] != cur:  # rows from i on belong to the new direction; row i - 1 is the cusp
            out.append((s, i - 1, cur))
            s, cur = i - 1, d[i]
    out.append((s, n - 1, cur))
    return out


class Tracker:
    """Drives one path per env. step() -> (steer normalized (B,), direction (B,) in {-1, 0, 1}, done (B,))."""

    def __init__(self, paths, params, look_fwd=5.0, look_rev=4.0, k_hitch=0.8, max_hitch=0.6):
        self.B = len(paths)
        self.paths = paths
        self.legs = [legs(p) if p is not None else [] for p in paths]
        self.leg = [0] * self.B
        self.idx = [0] * self.B
        self.done = torch.tensor([p is None or len(lg) == 0 for p, lg in zip(paths, self.legs)])
        self.p = params
        self.lf, self.lr, self.kh, self.mh = look_fwd, look_rev, k_hitch, max_hitch
        self.taxle = [None if p is None else K.trailer_axle(
            torch.cat([p[:, :4], p.new_zeros(p.shape[0], 2)], 1), _expand(params_row(params, b), p.shape[0]))
            for b, p in enumerate(paths)]

    def step(self, state, coast):
        """state (B, 6) env state; coast (B,) m needed to stop. Returns steer (B,) in [-1, 1], dir (B,), done (B,)."""
        B = self.B
        steer = torch.zeros(B)
        dirn = torch.zeros(B, dtype=torch.long)
        p = self.p
        taxle_now = K.trailer_axle(state, p)
        for b in range(B):
            if bool(self.done[b]):
                continue
            path = self.paths[b]
            s, e, d = self.legs[b][self.leg[b]]
            ref = state[b, :2] if d > 0 else taxle_now[b]
            pts = path[s:e + 1, :2] if d > 0 else self.taxle[b][s:e + 1]
            lo = max(self.idx[b] - s, 0)
            hi = min(lo + 40, pts.shape[0])
            j = lo + int(torch.argmin((pts[lo:hi] - ref).norm(dim=-1)))
            self.idx[b] = s + j
            arc = path[s:e + 1, PS]
            remaining = float(arc[-1] - arc[j])
            if remaining < float(coast[b]) + 0.2:
                if self.leg[b] + 1 >= len(self.legs[b]):
                    self.done[b] = True
                    continue
                self.leg[b] += 1
                self.idx[b] = self.legs[b][self.leg[b]][0]
                s, e, d = self.legs[b][self.leg[b]]
                ref = state[b, :2] if d > 0 else taxle_now[b]
                pts = path[s:e + 1, :2] if d > 0 else self.taxle[b][s:e + 1]
                arc = path[s:e + 1, PS]
                j = 0
            # lookahead target along the leg (extended straight past its end)
            look = self.lf if d > 0 else self.lr
            want = float(arc[j]) + look
            k = int(torch.searchsorted(arc.contiguous(), torch.tensor(want)).clamp(max=arc.shape[0] - 1))
            tgt = pts[k]
            over = want - float(arc[k])
            if over > 0 and pts.shape[0] > 1:
                dirv = pts[-1] - pts[-2]
                tgt = tgt + over * dirv / dirv.norm().clamp(min=1e-6)
            steer[b] = self._steer(state[b], tgt, ref, d, b)
            dirn[b] = d
        return steer, dirn, self.done.clone()

    # ---- public progress / deviation API (per env; values of finished or path-less envs are 0) -------------
    def leg_info(self):
        """List per env of (leg index, number of legs, direction +1/-1, or 0 when done)."""
        out = []
        for b in range(self.B):
            lg = self.legs[b]
            if bool(self.done[b]) or not lg:
                out.append((len(lg), len(lg), 0))
            else:
                out.append((self.leg[b], len(lg), lg[self.leg[b]][2]))
        return out

    def progress(self):
        """(B,) metres along the path at the current tracking index."""
        return torch.tensor([0.0 if self.paths[b] is None else float(self.paths[b][self.idx[b], PS])
                             for b in range(self.B)])

    def remaining(self):
        """(B,) metres from the tracking index to the end of the path (0 when done)."""
        return torch.tensor([0.0 if self.paths[b] is None or bool(self.done[b]) else
                             float(self.paths[b][-1, PS] - self.paths[b][self.idx[b], PS]) for b in range(self.B)])

    def remaining_leg(self):
        """(B,) metres from the tracking index to the current leg's cusp (end) (0 when done)."""
        out = torch.zeros(self.B)
        for b in range(self.B):
            if self.paths[b] is None or bool(self.done[b]):
                continue
            e = self.legs[b][self.leg[b]][1]
            out[b] = float(self.paths[b][e, PS] - self.paths[b][self.idx[b], PS])
        return out

    def deviation(self, state):
        """(B,) metres from the tracked reference point (tractor rear axle on forward legs, trailer axle on
        reverse legs) to the current leg's polyline (0 when done)."""
        out = torch.zeros(self.B)
        tax = K.trailer_axle(state, self.p)
        for b in range(self.B):
            if self.paths[b] is None or bool(self.done[b]):
                continue
            s, e, d = self.legs[b][self.leg[b]]
            pts = self.paths[b][s:e + 1, :2] if d > 0 else self.taxle[b][s:e + 1]
            ref = state[b, :2] if d > 0 else tax[b]
            if pts.shape[0] == 1:
                out[b] = float((pts[0] - ref).norm())
                continue
            a, c = pts[:-1], pts[1:]
            ab = c - a
            t = (((ref - a) * ab).sum(-1) / (ab * ab).sum(-1).clamp(min=1e-12)).clamp(0, 1)
            out[b] = float((a + t[:, None] * ab - ref).norm(dim=-1).min())
        return out

    def status(self, state):
        """Dict of per-env tensors: leg, legs, dir, progress, remaining, remaining_leg, deviation, done."""
        li = self.leg_info()
        return {"leg": torch.tensor([x[0] for x in li]), "legs": torch.tensor([x[1] for x in li]),
                "dir": torch.tensor([x[2] for x in li]), "progress": self.progress(), "remaining": self.remaining(),
                "remaining_leg": self.remaining_leg(), "deviation": self.deviation(state), "done": self.done.clone()}

    def _steer(self, st, tgt, ref, d, b):
        pr = params_row(self.p, b)
        L1, h, L2, ms = (float(getattr(pr, k)) for k in ("L1", "hitch_offset", "L2", "max_steer"))
        yaw, hitch = st[K.YAW], st[K.HITCH]
        if d > 0:  # pure pursuit, tractor rear axle; left-positive steering
            dv = tgt - ref
            f, lf = K.fwd(yaw), K.left(yaw)
            alpha = torch.atan2((dv * lf).sum(), (dv * f).sum())
            delta = torch.atan(2 * L1 * torch.sin(alpha) / dv.norm().clamp(min=1.0))
        else:  # pure pursuit on the trailer axle in reverse -> desired hitch -> steering
            y2 = yaw + hitch
            dv = tgt - ref
            back, lb = -K.fwd(y2), -K.left(y2)
            alpha = torch.atan2((dv * lb).sum(), (dv * back).sum())
            kappa = 2 * torch.sin(alpha) / dv.norm().clamp(min=1.0)   # trailer yaw per metre of reverse travel
            hd = torch.asin((kappa * L2).clamp(-0.95, 0.95)).clamp(-self.mh, self.mh)
            w1 = (torch.sin(hitch) / L2 - self.kh * (hd - hitch)) / (1 - h * torch.cos(hitch) / L2)
            delta = torch.atan(-L1 * w1)
        return float((delta / ms).clamp(-1, 1))


def params_row(p, b):
    return K.Params(**{f.name: getattr(p, f.name).reshape(-1)[min(b, getattr(p, f.name).numel() - 1)]
                       for f in fields(p)})


# ---- obstacles near the slot: handoff candidates whose expert sweep is clear --------------------------------
SWEEP_KEYS = ("rig", "yard", "box", "cones", "start", "checkpoints", "failure", "rescue")


def layout_key(spec):
    """Short hash of everything a sweep library depends on (not obstacles, names or world_origin)."""
    import hashlib
    import json
    d = {k: spec.get(k) for k in SWEEP_KEYS}
    return hashlib.sha1(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:12]


@dataclass
class Grid:
    x0: float
    z0: float
    res: float
    nx: int
    nz: int

    @classmethod
    def around(cls, polygon, pad=6.0, res=0.25):
        lo, hi = polygon.min(0).values - pad, polygon.max(0).values + pad
        return cls(float(lo[0]), float(lo[1]), res, math.ceil(float(hi[0] - lo[0]) / res),
                   math.ceil(float(hi[1] - lo[1]) / res))

    def index(self, pts):
        """(..., 2) world points -> (...) flat cell index, -1 outside the grid."""
        i = torch.floor((pts[..., 0] - self.x0) / self.res).long()
        j = torch.floor((pts[..., 1] - self.z0) / self.res).long()
        ok = (i >= 0) & (i < self.nx) & (j >= 0) & (j < self.nz)
        return torch.where(ok, j * self.nx + i, -1)

    def centres(self, idx):
        idx = idx.long()
        return torch.stack(((idx % self.nx).float() + 0.5, (idx // self.nx).float() + 0.5), -1) * self.res + \
            torch.tensor([self.x0, self.z0])


def footprint_points(rects, spacing=0.2, interior=False):
    """Points on (or, interior=True, filling) footprints rects (..., 5) -> (..., P, 2)."""
    if interior:
        n_l = math.ceil(2 * float(rects[..., 3].max()) / spacing) + 1
        n_w = math.ceil(2 * float(rects[..., 4].max()) / spacing) + 1
        a = torch.linspace(-1, 1, n_l, device=rects.device)
        b = torch.linspace(-1, 1, n_w, device=rects.device)
        u = (a[:, None].expand(n_l, n_w)).reshape(-1)
        w = (b[None, :].expand(n_l, n_w)).reshape(-1)
        f, lf = K.fwd(rects[..., 2])[..., None, :], K.left(rects[..., 2])[..., None, :]
        return rects[..., None, :2] + (u[:, None] * rects[..., 3:4, None]) * f + (w[:, None] * rects[..., 4:5, None]) * lf
    cs = S.corners(rects)  # (..., 4, 2)
    n = math.ceil(2 * float(rects[..., 3].max()) / spacing) + 1
    t = torch.linspace(0, 1, n, device=rects.device)[:, None]
    a, b = cs[..., None, :], cs.roll(-1, -2)[..., None, :]
    return (a * (1 - t) + b * t).reshape(*cs.shape[:-2], 4 * n, 2)


def obstacle_distance(sc, pts):
    """(N, 2) points -> (N,) distance to the nearest obstacle surface (inf without obstacles; <= 0 inside)."""
    out = torch.full(pts.shape[:1], float("inf"))
    if sc.obstacle_circles.shape[0]:
        c = sc.obstacle_circles.to(pts)
        out = torch.minimum(out, ((pts[:, None] - c[:, :2]).norm(dim=-1) - c[:, 2]).amin(-1))
    if sc.obstacle_rects.shape[0]:
        out = torch.minimum(out, S.point_rect_distance(pts, sc.obstacle_rects.to(pts)).amin(0))
    return out


@dataclass
class Sweeps:
    """Candidate handoff poses and, per candidate, the grid cells covered by the rig in simulated expert dockings
    from (near) that pose (union over randomized speeds/timing and handoff errors, successful attempts only)."""
    poses: torch.Tensor     # (K, 4) x, z, yaw, hitch (scenario frame); row 0 = the spec's start
    success: torch.Tensor   # (K,) fraction of simulated dockings that succeeded
    cells: list             # K int32 tensors of flat grid indices
    grid: Grid
    meta: dict

    def save(self, path):
        """torch file; subclasses (e.g. lofisim.sweeps.FrameSweeps) and their grids load back as themselves."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save({"poses": self.poses, "success": self.success, "cells": self.cells,
                    "grid": vars(self.grid), "meta": self.meta,
                    "cls": f"{type(self).__module__}:{type(self).__name__}",
                    "grid_cls": f"{type(self.grid).__module__}:{type(self.grid).__name__}"}, path)

    @classmethod
    def load(cls, path, spec=None):
        import importlib
        d = torch.load(path, weights_only=False)

        def get(name, default):
            if not name:
                return default
            mod, _, attr = name.partition(":")
            return getattr(importlib.import_module(mod), attr)
        kind, gkind = get(d.get("cls"), cls), get(d.get("grid_cls"), Grid)
        out = kind(d["poses"], d["success"], d["cells"], gkind(**d["grid"]), d["meta"])
        if spec is not None and "layout_key" in out.meta and out.meta["layout_key"] != layout_key(spec):
            raise ValueError(f"{path}: built for another layout/rig (key {out.meta.get('layout_key')} != "
                             f"{layout_key(spec)}); use lofisim.sweeps.library(spec, expert) (box frame, one per "
                             "slot shape) or rebuild with python -m rl.expert.anywhere --build-sweeps")
        return out

    def lane_mask(self):
        """(cells,) bool of grid cells never checked against obstacles (None here; see lofisim.sweeps)."""

    def clearance(self, sc):
        """(K,) smallest distance from a swept cell to an obstacle, minus half a cell diagonal (conservative).
        One distance per used grid cell (a distance field), then a min per candidate: fast with many obstacles."""
        out = torch.full((len(self.cells),), float("inf"))
        if not sc.has_obstacles:
            return out
        used = [c.long() for c in self.cells if c.numel()]
        if not used:
            return out
        allc = torch.unique(torch.cat(used))
        lane = self.lane_mask()
        if lane is not None:
            allc = allc[~lane[allc]]
        dist = torch.full((self.grid.nx * self.grid.nz,), float("inf"))
        for a in range(0, allc.numel(), 20000):
            part = allc[a:a + 20000]
            dist[part] = obstacle_distance(sc, self.grid.centres(part))
        for k, c in enumerate(self.cells):
            if c.numel():
                out[k] = float(dist[c.long()].min()) - self.grid.res * 0.7072
        return out


def default_sweeps_path(spec, root=None):
    root = Path(root) if root else Path(__file__).resolve().parents[1] / "data/route"
    return root / f"sweeps_{spec.get('name', 'scenario')}_{layout_key(spec)}.pt"


def find_sweeps(spec, root=None, expert=None, build_missing=False):
    """The sweep library for this spec: data/route/sweeps_*_<layout_key>.pt (rl.expert.anywhere --build-sweeps),
    else (expert given) the box-frame library of lofisim.sweeps for this slot shape (built if build_missing), or
    None."""
    root = Path(root) if root else Path(__file__).resolve().parents[1] / "data/route"
    hits = sorted(root.glob(f"sweeps_*_{layout_key(spec)}.pt")) if root.exists() else []
    if hits:
        return Sweeps.load(hits[0], spec)
    if expert is None:
        return None
    from . import sweeps as SW
    lib = SW.library(spec, expert, build_missing=build_missing, show=lambda *_: None)
    return None if lib is None else SW.for_spec(lib, spec)


@dataclass
class DockPlan:
    path: torch.Tensor      # route (N, 7) to the handoff, or None
    goal: torch.Tensor      # handoff pose (4,) used (expert starts there)
    candidate: int          # index into Sweeps.poses (-1: the spec start without a library)
    status: str             # ok | no_clear_handoff | no_route
    tried: list             # [(candidate, planner status, seconds)]
    sweep_clearance: float  # m, of the chosen candidate (inf without obstacles)
    kind: str = "handoff"   # handoff (route, then the expert backs in) | slot (route all the way into the box)
    closure_row: int = None  # kind slot: row where the closed-loop reverse-in (closure_steer) starts
    infeasible: str = None  # why the layout cannot be docked at all (slot_infeasible), if known


def plan_docking(sc, params, start, sweeps=None, cfg=None, sweep_margin=0.5, min_success=0.95,
                 max_tries=4, steer0=0.0, slot=False, slot_tries=6, slot_nodes=15000, prefer=None):
    """Route from `start` to a handoff pose from which the expert can back in without touching an obstacle.
    Without sweeps: the spec start (same as Planner(sc, params, cfg).plan). With sweeps (with or without
    obstacles): candidates with success >= min_success (a library already zeroes candidates whose sweep leaves
    the yard) whose sweep clears every obstacle by sweep_margin; row 0 (the trained start) first if it passes,
    then candidates near `prefer` (x, z, yaw) if given, then by Dubins distance from `start`; up to max_tries
    are planned. slot=True: if none works, plan_slot() (experimental: SlotPlanner into the box)."""
    cfg = RouteConfig() if cfg is None else cfg
    start = torch.as_tensor(start, dtype=torch.float32)
    if sweeps is None:
        pl = Planner(sc, params, cfg)
        path = pl.plan(start, steer0)
        return DockPlan(path, pl.goal, -1, "ok" if path is not None else "no_route",
                        [(-1, pl.last_status, pl.last_time)], float("inf") if not sc.has_obstacles else float("nan"))
    clr = sweeps.clearance(sc)
    margins = sweep_margin if isinstance(sweep_margin, (tuple, list)) else (sweep_margin,)
    for m in margins:  # tiers: the widest margin that leaves a candidate
        ok = (clr > m) & (sweeps.success >= min_success)
        idx = torch.nonzero(ok).flatten()
        if idx.numel():
            break
    if idx.numel() == 0:
        if slot:
            return plan_slot(sc, params, start, sweeps, cfg, slot_tries, slot_nodes, steer0, "no_clear_handoff")
        return DockPlan(None, None, -1, "no_clear_handoff", [], float("nan"))
    poses = sweeps.poses[idx]
    d = dubins_length(start[None, :3].expand(len(idx), 3), poses[:, :3], cfg.heur_radius)
    d = d + 30.0 * (1.0 - sweeps.success[idx])  # prefer the most reliable candidates
    if prefer is not None:  # candidates near the preferred set-up pose (x, z, yaw) first
        pr = torch.as_tensor(prefer, dtype=torch.float32)
        near = torch.hypot(poses[:, 0] - pr[0], poses[:, 1] - pr[1]) + 10.0 * K.wrap(poses[:, 2] - pr[2]).abs()
        d = d + 1000.0 * near
    d = torch.where(idx == 0, -1.0, d)  # the trained start (row 0) first
    tried = []
    for j in torch.argsort(d).tolist()[:max_tries]:
        k = int(idx[j])
        pl = Planner(sc, params, cfg, goal=sweeps.poses[k])
        path = pl.plan(start, steer0)
        tried.append((k, pl.last_status, round(pl.last_time, 2)))
        if path is not None:
            return DockPlan(path, sweeps.poses[k].clone(), k, "ok", tried, float(clr[k]))
    if slot:
        out = plan_slot(sc, params, start, sweeps, cfg, slot_tries, slot_nodes, steer0, "no_route")
        out.tried = tried + out.tried
        return out
    return DockPlan(None, None, -1, "no_route", tried, float("nan"))


def plan_slot(sc, params, start, sweeps=None, cfg=None, tries=6, nodes=15000, steer0=0.0, why="no_route"):
    """Route all the way into the box (SlotPlanner): first straight from `start`, then via set-up poses (the sweep
    library's candidates, nearest first): SlotPlanner from the set-up pose, Planner from `start` to it. Returns a
    DockPlan of kind "slot" (status ok), or status `why` with `infeasible` set when slot_infeasible() proves that
    no docking exists."""
    from dataclasses import replace
    cfg = RouteConfig() if cfg is None else cfg
    start = torch.as_tensor(start, dtype=torch.float32)
    tried = []
    bad = slot_infeasible(sc, params)
    if bad is not None:
        return DockPlan(None, None, -1, why, tried, float("nan"), "slot", None,
                        f"no hitch angle clears the obstacles with the trailer {bad:g} m deep in the box")
    sp = SlotPlanner(sc, params, replace(cfg, max_nodes=nodes * 2))
    path = sp.plan(start, steer0)
    tried.append(("slot", sp.last_status, round(sp.last_time, 2)))
    if path is not None:
        return DockPlan(path, None, -1, "ok", tried, float("nan"), "slot", sp.closure_row)
    if sweeps is None:
        return DockPlan(None, None, -1, why, tried, float("nan"), "slot")
    poses = sweeps.poses
    free = ~blocked(sc, poses, params, cfg.margin)
    if sc.has_obstacles:
        r = _grown(sc, poses, params, cfg.margin)
        free &= S.obstacle_clearance(sc, r) > cfg.obstacle_margin - cfg.margin
    idx = torch.nonzero(free).flatten()
    if idx.numel() == 0:
        return DockPlan(None, None, -1, why, tried, float("nan"), "slot")
    d = dubins_length(start[None, :3].expand(len(idx), 3), poses[idx, :3], cfg.heur_radius)
    for j in torch.argsort(d).tolist()[:tries]:
        k = int(idx[j])
        sp = SlotPlanner(sc, params, replace(cfg, max_nodes=nodes))
        tail = sp.plan(poses[k])
        tried.append((f"slot@{k}", sp.last_status, round(sp.last_time, 2)))
        if tail is None:
            continue
        pl = Planner(sc, params, cfg, goal=poses[k])
        head = pl.plan(start, steer0)
        tried.append((k, pl.last_status, round(pl.last_time, 2)))
        if head is None:
            continue
        tail = tail.clone()
        tail[:, PS] += float(head[-1, PS])
        path = torch.cat([head, tail[1:]], 0)
        return DockPlan(path, poses[k].clone(), k, "ok", tried, float("nan"), "slot",
                        head.shape[0] - 1 + sp.closure_row)
    return DockPlan(None, None, -1, why, tried, float("nan"), "slot")


# ---- speed limits for the driver -----------------------------------------------------------------------------
def speed_limits(sc, path, params, near=1.5, slow=0.35):
    """(N,) speed factor in [slow, 1] per path row: slow where the footprint passes within `near` m of an obstacle
    (linear up to 1 at 2 * near). Multiply the creep speed by it (deploy driver)."""
    if not sc.has_obstacles:
        return torch.ones(path.shape[0])
    st = torch.cat([path[:, :4], path.new_zeros(path.shape[0], 2)], 1)
    clr = S.obstacle_clearance(sc, sc.rects(st, _expand(params, path.shape[0])))
    return (slow + (1 - slow) * ((clr - near) / near).clamp(0, 1)).clamp(slow, 1.0)


# ---- into the slot: hybrid A* plus a closed-loop reverse-in closure --------------------------------------------
@dataclass
class SlotConfig:
    rev_steers: tuple = (-0.6, -0.3, -0.1, 0.0, 0.1, 0.3, 0.6)
    rev_max_hitch: float = 0.6
    margin: float = 0.3             # yard / box lines / cones while searching (the closure checks without margin)
    obstacle_margin: float = 0.6    # obstacles while searching
    closure_obstacle_margin: float = 0.3
    closure_ds: float = 0.25        # m per closure step
    closure_len: float = 45.0       # m of reverse at most
    closure_lat: float = 0.2        # m, end tolerance (C3 max_lateral 0.25)
    closure_theta: float = 0.06     # rad (C3 0.087)
    closure_depth_extra: float = 0.4  # stop this far past C3 min_depth
    closure_hitch: float = 1.0      # rad, abort the closure beyond
    max_closures: int = 24          # closure attempts per expanded batch
    robust: tuple = ()              # extra start errors the closure must survive: (m left, m ahead, yaw, hitch)
    robust_steer: tuple = ()        # ...and wheel-angle offsets (rad); the closure already simulates the rig's
    #                                 speed and steering response, so none by default


def closure_steer(sc, state, p):
    """Normalized reverse steering of the geometric docking controller (lofisim.planner.steer, reverse branch)."""
    from types import SimpleNamespace

    from . import planner as GP
    B = state.shape[0]
    z = torch.zeros(B, dtype=torch.bool)
    env = SimpleNamespace(state=state, params=p, sc=sc, speed_mode="action", gear=-torch.ones(B),
                          human=SimpleNamespace(positioning=z, pulling=z))
    return GP.steer(env)


class SlotPlanner(Planner):
    """Plan from any pose all the way into the box: hybrid A* (forward and reverse primitives, as Planner) whose
    goal test is a closure: from an expanded pose, reverse with the geometric docking controller (hitch-stabilised,
    lofisim.planner) and check that the rig ends inside the C3 tolerance without touching anything (box lines and
    cones without margin, obstacles with closure_obstacle_margin). The path's last leg is that reverse run;
    `closure_row` is where it starts (drive it with closure_steer, closed loop). Used when no handoff candidate's
    expert sweep is clear, or when a docking had to be stopped near an obstacle."""

    def __init__(self, sc, params, cfg=None, slot=None):
        cfg = RouteConfig() if cfg is None else cfg
        self.slot = SlotConfig() if slot is None else slot
        from dataclasses import replace
        cfg = replace(cfg, rev_steers=self.slot.rev_steers, rev_max_hitch=self.slot.rev_max_hitch,
                      margin=self.slot.margin, obstacle_margin=self.slot.obstacle_margin, grid_heuristic=False,
                      final_run=0.0)
        L2 = float(params.L2.reshape(-1)[0])
        h = float(params.hitch_offset.reshape(-1)[0])
        pre = sc.box_center - (8.0 + L2 - h) * sc.into  # tractor axle with the trailer axle 8 m before the opening
        goal = torch.tensor([float(pre[0]), float(pre[1]), sc.into_yaw + math.pi, 0.0])
        super().__init__(sc, params, cfg, goal=goal)
        self.closure_row = None
        self.c3 = sc.spec["checkpoints"]["C3"]

    def approach_free(self):  # no handoff approach line here
        return float("inf")

    def at_goal(self, pose, goal=None):  # the goal is the closure, never a pose
        return torch.zeros(pose.shape[0], dtype=torch.bool)

    def heuristic(self, pose):
        st = torch.cat([pose, pose.new_zeros(pose.shape[0], 2)], 1)
        p = _expand(self.p, pose.shape[0])
        err = self.sc.trailer_errors(st, p)
        d = torch.hypot(err["axle_u"], (err["axle_depth"] + 2.0).clamp(max=0))
        return self.cfg.heur_w * (d + 6.0 * err["theta"].abs() + self.cfg.heur_hitch * pose[:, 3].abs())

    def on_approach(self, pose, steer=None):
        st = torch.cat([pose, pose.new_zeros(pose.shape[0], 2)], 1)
        err = self.sc.trailer_errors(st, _expand(self.p, pose.shape[0]))
        ok = (err["axle_depth"] < 1.0) & (err["axle_depth"] > -30) & (err["axle_u"].abs() < 9) & \
            (err["theta"].abs() < 1.1)
        return ok, torch.zeros(pose.shape[0])

    def closure(self, pose, steer, v0=None):
        """pose (N, 4), steer (N,) rad -> (ok (N,), trajectories list of (n, 5)). Simulates what a driver does live:
        the rig's own speed response (lofisim kinematics.advance at 10 Hz, 2 substeps, reverse creep from v0,
        default standing), closure_steer every step, stop commanded once the trailer rear (plus the stopping
        distance) reaches C3 min_depth + closure_depth_extra; ok if it stands inside the tolerance untouched."""
        sl, sc = self.slot, self.sc
        N = pose.shape[0]
        p = _expand(self.p, N)
        v = torch.zeros(N) if v0 is None else v0
        st = torch.cat([pose, v[:, None], steer[:, None]], 1)
        live = torch.ones(N, dtype=torch.bool)
        ok = torch.zeros(N, dtype=torch.bool)
        braking = torch.zeros(N, dtype=torch.bool)
        rows = [[] for _ in range(N)]
        target = self.c3["min_depth"] + sl.closure_depth_extra
        dt = 0.1
        creep = p.creep_rev
        for k in range(int(sl.closure_len / (float(creep.min()) * dt)) + 60):
            cmd = closure_steer(sc, st, p)
            err = sc.trailer_errors(st, p)
            vv = st[:, K.V].abs()
            coast = vv * p.speed_tau + vv * vv / (2 * p.accel_max)
            braking |= err["depth"] + coast >= target
            vt = torch.where(braking, torch.zeros(N), -creep)
            for _ in range(2):
                st = torch.where(live[:, None], K.advance(st, vt, cmd, p, dt / 2), st)
            bad = contacts(sc, st[:, :4], self.p, 0.0).any(-1) | (st[:, 3].abs() > sl.closure_hitch)
            if sc.has_obstacles:
                bad |= S.obstacle_clearance(sc, sc.rects(st, p)) < sl.closure_obstacle_margin
            if k % 2 == 0:
                for i in torch.nonzero(live).flatten().tolist():
                    rows[i].append(torch.cat([st[i, :4], st[i, 5:6]]))
            err = sc.trailer_errors(st, p)
            stopped = live & braking & (st[:, K.V].abs() < 0.02)
            good = stopped & (err["lateral"].abs() <= sl.closure_lat) & (err["theta"].abs() <= sl.closure_theta) & \
                (err["depth"] >= self.c3["min_depth"]) & (err["depth"] <= sc.box_depth - 0.05) & ~bad
            ok |= good
            live &= ~(bad | stopped)
            if not bool(live.any()):
                break
        return ok, [torch.stack(r) if r else torch.zeros(0, 5) for r in rows]

    def robust_closure(self, pose, steer):
        """closure() from pose and from pose shifted by each of slot.robust; ok only if all succeed."""
        ok, tr = self.closure(pose, steer)
        if not self.slot.robust or not bool(ok.any()):
            return ok, tr
        idx = torch.nonzero(ok).flatten()
        for dl, da, dy, dh in self.slot.robust:
            q = pose[idx].clone()
            q[:, :2] += dl * K.left(q[:, 2]) + da * K.fwd(q[:, 2])
            q[:, 2] += dy
            q[:, 3] += dh
            ok2, _ = self.closure(q, steer[idx])
            ok[idx] &= ok2
        for ds in self.slot.robust_steer:
            s2 = (steer[idx] + ds).clamp(-self.max_steer, self.max_steer)
            ok2, _ = self.closure(pose[idx], s2)
            ok[idx] &= ok2
        return ok, tr

    def _search(self, start, steer0, t0):
        c, sl = self.cfg, self.slot
        nodes_pose, nodes_steer, nodes_dir, nodes_tgt = [start], [steer0], [0], [0.0]
        parent, g_cost, trajs = [-1], [0.0], [None]
        escaped = [self.near is None]
        closed = set()
        P = len(self.prim_v)
        self.last_status = "exhausted"
        cap = c.max_nodes if self._node_cap is None else min(c.max_nodes, self._node_cap)
        # the start itself may already close
        ok0, tr0 = self.robust_closure(start[None], torch.tensor([steer0]))
        if bool(ok0[0]):
            self.last_status, self.last_nodes = "ok", 1
            return self._slot_path([], tr0[0], start, steer0)
        heap = [(float(self.heuristic(start[None])[0]), 0)]
        while heap and len(nodes_pose) < cap:
            if self._stop():
                break
            batch = []
            while heap and len(batch) < c.batch:
                _, i = heapq.heappop(heap)
                k = self.key(nodes_pose[i].tolist(), nodes_dir[i])
                if k in closed:
                    continue
                closed.add(k)
                batch.append(i)
            if not batch:
                break
            n = len(batch)
            pose = torch.stack([nodes_pose[i] for i in batch]).repeat_interleave(P, 0)
            steer = torch.tensor([nodes_steer[i] for i in batch]).repeat_interleave(P)
            v = self.prim_v.repeat(n)
            tgt = self.prim_s.repeat(n) * self.max_steer
            ignore = None
            if self.near is not None:
                ignore = torch.tensor([not escaped[i] for i in batch]).repeat_interleave(P)
            traj, ok = self.rollout(pose, steer, v, tgt, None, ignore)
            end = traj[:, -1]
            line, _ = self.on_approach(end[:, :4])
            h = self.heuristic(end[:, :4])
            if ignore is not None and bool((ok & ignore).any()):
                clear_now = ~contacts(self.sc, end[:, :4], self.p, c.margin)[:, self.near].any(-1)
            else:
                clear_now = torch.ones(len(v), dtype=torch.bool)
            cand = torch.nonzero(ok & line).flatten()
            if cand.numel():
                cand = cand[torch.argsort(h[cand])][:sl.max_closures]
                cok, ctr = self.robust_closure(end[cand, :4], end[cand, 4])
            new = {}
            for j in torch.nonzero(ok).flatten().tolist():
                i = batch[j // P]
                d = int(v[j])
                g = g_cost[i] + c.ds * (1.0 if d > 0 else c.w_rev) + \
                    (c.w_switch if nodes_dir[i] not in (0, d) else 0.0) + \
                    c.w_steer * abs(float(tgt[j]) - nodes_tgt[i]) / self.max_steer
                nid = len(nodes_pose)
                nodes_pose.append(end[j, :4].clone())
                nodes_steer.append(float(end[j, 4]))
                nodes_dir.append(d)
                nodes_tgt.append(float(tgt[j]))
                parent.append(i)
                escaped.append(escaped[i] or bool(clear_now[j]))
                g_cost.append(g)
                trajs.append(traj[j])
                new[j] = nid
                heapq.heappush(heap, (g + float(h[j]), nid))
            if cand.numel() and bool(cok.any()):
                k = int(torch.nonzero(cok).flatten()[0])
                nid = new[int(cand[k])]
                chain = []
                while nid > 0:
                    chain.append(nid)
                    nid = parent[nid]
                segs = [(trajs[q], nodes_dir[q]) for q in reversed(chain)]
                self.last_status, self.last_nodes = "ok", len(nodes_pose)
                return self._slot_path(segs, ctr[k], start, steer0)
        if len(nodes_pose) >= cap:
            self.last_status = "max_nodes"
        self.last_nodes = len(nodes_pose)
        return None

    def _slot_path(self, segs, closure, start, steer0):
        first = segs[0][1] if segs else -1
        rows = [torch.tensor([[*start.tolist(), steer0, float(first)]])]
        for t, d in segs:
            rows.append(torch.cat([t, torch.full((t.shape[0], 1), float(d))], 1))
        n0 = sum(r.shape[0] for r in rows)
        rows.append(torch.cat([closure, -torch.ones(closure.shape[0], 1)], 1))
        path = torch.cat(rows, 0)
        ds = torch.zeros(path.shape[0])
        ds[1:] = torch.hypot(path[1:, 0] - path[:-1, 0], path[1:, 1] - path[:-1, 1])
        self.closure_row = n0 - 1
        return torch.cat([path, ds.cumsum(0)[:, None]], 1)


def slot_infeasible(sc, params, depths=(4.0, 8.0, 12.0, 16.5), hitches=41):
    """Necessary condition for docking at all: for every trailer-rear depth in `depths` some hitch angle must leave
    the rig (trailer straight and centred in the box) clear of the obstacles. Returns the first depth where no
    hitch works (the layout is infeasible), or None."""
    if not sc.has_obstacles:
        return None
    p = _expand(params, hitches)
    back = float(params.L2.reshape(-1)[0] + sc.spec["rig"]["trailer"]["rear_overhang"])
    y2 = sc.into_yaw + math.pi  # trailer heading when reversed straight in
    for d in depths:
        rear = sc.box_center + d * sc.into
        king = rear + back * K.fwd(torch.tensor(y2))  # kingpin ahead of the rear
        hs = torch.linspace(-1.2, 1.2, hitches)
        yaw1 = y2 - hs
        axle = king - float(params.hitch_offset.reshape(-1)[0]) * K.fwd(yaw1)
        st = torch.stack([axle[:, 0], axle[:, 1], yaw1, hs, torch.zeros(hitches), torch.zeros(hitches)], 1)
        if bool((S.obstacle_clearance(sc, sc.rects(st, p)) < 0).all()):
            return d
    return None
