"""Two-stage route for a large, non-convex yard (the drivable region of roads + lot from ats_map.drivable).

lofisim.route's hybrid A* is exact but slow over a few hundred metres of road (82 s for 380 m measured on the
Council Bluffs food-factory region, 30 s cap: timeout). For a far start:
  1. corridor: Dijkstra on a 1 m grid of the yard polygon minus obstacles, cost growing near the yard edge and
     obstacles (keeps to the middle of the road), from the truck to the goal; the cells closer than `clear` m to an
     edge or obstacle are not used. The cell path is smoothed (moving average, `smooth` m window) and resampled every
     0.25 m (the Tracker's row spacing) into forward rows (x, z, yaw from the tangent, hitch 0, steer from the
     curvature, dir +1, arc length).
  2. finish: lofisim.route.Planner (unchanged) from the corridor pose `finish` m before the goal (along the corridor)
     to the goal: the manoeuvring part near the lot, short enough to plan in seconds.
  3. if the truck faces away from the corridor (> 70 deg), a first Planner leg turns it onto the corridor `turn` m
     ahead (it may reverse); otherwise the corridor starts at the truck.
  4. check: the whole route is driven in the kinematic model with the route Tracker at 0.8 m/s (the trailer's real
     off-tracking in the turns) and every simulated pose's tractor + trailer footprint (grown 0.2 m) is checked
     against the yard polygon, the box lines, cones and obstacles (lofisim.route.blocked = lofisim.scenario
     encroachment); a pose more than 1.2 m off a forward leg also fails (deploy.route_drive would replan). Each
     failing stretch is replanned by the planner from the simulated pose 15 m before to the first clear route pose
     20 m after (x2, x3 on further tries) and spliced in; up to 5 repairs, else no route.
The stages are concatenated into one path (lofisim.route path columns), so deploy.route_drive's RouteFollower,
replans and the live map work unchanged. plan_two_stage() returns (path or None, info).
"""
from __future__ import annotations

import heapq
import math
import time
from dataclasses import replace

import numpy as np
import torch

from lofisim import kinematics as K
from lofisim.route import PDIR, PHITCH, PS, PSTEER, PX, PYAW, PZ, Planner, RouteConfig, Tracker, blocked


def _yaw_of(dx, dz):
    return math.atan2(-dx, -dz)


def free_grid(sc, res=1.0, clear=2.2, pad=1.0):
    """(x0, z0, res, clearance (nz, nx) m, usable bool (nz, nx)) for the yard polygon and obstacles of sc."""
    from matplotlib.path import Path

    from lofisim.route import obstacle_distance
    poly = sc.polygon.cpu().numpy()
    lo, hi = poly.min(0) - pad, poly.max(0) + pad
    nx, nz = int((hi[0] - lo[0]) / res) + 1, int((hi[1] - lo[1]) / res) + 1
    xs = lo[0] + (np.arange(nx) + 0.5) * res
    zs = lo[1] + (np.arange(nz) + 0.5) * res
    X, Z = np.meshgrid(xs, zs)
    pts = np.stack([X.ravel(), Z.ravel()], -1)
    inside = Path(poly).contains_points(pts).reshape(nz, nx)
    if sc.has_obstacles:
        od = obstacle_distance(sc, torch.tensor(pts, dtype=torch.float32)).numpy().reshape(nz, nx)
        inside &= od > res * 0.5
    # clearance: 8-neighbour BFS distance (in m) from every blocked cell (chamfer approximation)
    INF = 1e9
    dist = np.where(inside, INF, 0.0)
    # two-pass chamfer distance transform (1, sqrt 2)
    d = dist.copy()
    s2 = math.sqrt(2.0)
    for j in range(nz):
        row = d[j]
        if j > 0:
            up = d[j - 1]
            row = np.minimum(row, up + 1.0)
            row[1:] = np.minimum(row[1:], up[:-1] + s2)
            row[:-1] = np.minimum(row[:-1], up[1:] + s2)
        for i in range(1, nx):
            row[i] = min(row[i], row[i - 1] + 1.0)
        d[j] = row
    for j in range(nz - 1, -1, -1):
        row = d[j]
        if j < nz - 1:
            dn = d[j + 1]
            row = np.minimum(row, dn + 1.0)
            row[1:] = np.minimum(row[1:], dn[:-1] + s2)
            row[:-1] = np.minimum(row[:-1], dn[1:] + s2)
        for i in range(nx - 2, -1, -1):
            row[i] = min(row[i], row[i + 1] + 1.0)
        d[j] = row
    clr = d * res
    return float(lo[0]), float(lo[1]), res, clr, clr >= clear


class Grid2:
    """free_grid() of a scenario plus cell helpers and a Dijkstra search."""

    def __init__(self, sc, res=1.0, clear=2.2, k_edge=6.0):
        self.x0, self.z0, self.res, self.clr, self.ok = free_grid(sc, res, clear)
        self.cost = 1.0 + k_edge / np.maximum(self.clr, 0.5)
        self.nz, self.nx = self.ok.shape

    def xy(self, c):
        return self.x0 + (c[1] + 0.5) * self.res, self.z0 + (c[0] + 0.5) * self.res

    def cell(self, p, ok=None):
        ok = self.ok if ok is None else ok
        i, j = int((p[0] - self.x0) / self.res), int((p[1] - self.z0) / self.res)
        i, j = min(max(i, 0), self.nx - 1), min(max(j, 0), self.nz - 1)
        if ok[j, i]:
            return j, i
        lo_j, lo_i = max(0, j - 12), max(0, i - 12)
        idx = np.argwhere(ok[lo_j:j + 13, lo_i:i + 13])
        if idx.size == 0:
            return None
        jj, ii = idx[np.argmin((idx[:, 0] + lo_j - j) ** 2 + (idx[:, 1] + lo_i - i) ** 2)]
        return int(jj + lo_j), int(ii + lo_i)

    def behind_mask(self, x, z, yaw, r=14.0):
        """ok without the half disc of radius r behind a pose (forces a search to leave forward)."""
        X = self.x0 + (np.arange(self.nx) + 0.5) * self.res
        Z = self.z0 + (np.arange(self.nz) + 0.5) * self.res
        XX, ZZ = np.meshgrid(X, Z)
        f = (-math.sin(yaw), -math.cos(yaw))
        dx, dz = XX - x, ZZ - z
        back = (dx * f[0] + dz * f[1] < -1.0) & (dx * dx + dz * dz < r * r)
        return self.ok & ~back

    def search(self, s, goal=None, ok=None, accept=None):
        """Dijkstra / A* from cell s to cell goal, or to the first popped cell with accept(cell) true.
        Returns the cell path [(j, i)] or None."""
        ok = self.ok if ok is None else ok
        best = np.full(ok.shape, np.inf)
        prev = -np.ones(ok.shape + (2,), dtype=np.int32)
        best[s] = 0.0

        def h(c):
            return 0.0 if goal is None else math.hypot(c[1] - goal[1], c[0] - goal[0])
        heap = [(h(s), 0.0, s)]
        steps = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0), (-1, -1, 1.414), (-1, 1, 1.414),
                 (1, -1, 1.414), (1, 1, 1.414)]
        end = None
        while heap:
            _, c, cur = heapq.heappop(heap)
            if c > best[cur]:
                continue
            if cur == goal or (accept is not None and accept(cur)):
                end = cur
                break
            j, i = cur
            for dj, di, L in steps:
                jj, ii = j + dj, i + di
                if 0 <= jj < self.nz and 0 <= ii < self.nx and ok[jj, ii]:
                    nc = c + L * 0.5 * (self.cost[j, i] + self.cost[jj, ii])
                    if nc < best[jj, ii]:
                        best[jj, ii] = nc
                        prev[jj, ii] = (j, i)
                        heapq.heappush(heap, (nc + h((jj, ii)), nc, (jj, ii)))
        if end is None:
            return None
        out, cur = [], end
        while cur != s:
            out.append(cur)
            cur = tuple(int(v) for v in prev[cur])
        out.append(s)
        out.reverse()
        return out


def corridor(sc, start_xy, goal_xy, res=1.0, clear=2.2, k_edge=6.0, grid=None, ok=None):
    """Cell-centre path [(x, z)] from start to goal through the usable cells (the nearest usable cell to each end is
    used), or None. Cost per step: length * (1 + k_edge / clearance)."""
    g2 = grid or Grid2(sc, res, clear, k_edge)
    s, g = g2.cell(start_xy, ok), g2.cell(goal_xy, ok)
    if s is None or g is None:
        return None
    cells = g2.search(s, g, ok)
    return None if cells is None else [g2.xy(c) for c in cells]


def smooth_resample(pts, smooth=8.0, step=0.25):
    """Moving-average smoothing (window `smooth` m) then resampling every `step` m: (M, 2) numpy."""
    P = np.asarray(pts, dtype=float)
    if len(P) < 2:
        return P
    seg = np.hypot(*np.diff(P, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    u = np.arange(0.0, s[-1] + 1e-9, 0.5)
    Q = np.stack([np.interp(u, s, P[:, 0]), np.interp(u, s, P[:, 1])], -1)
    w = max(1, int(smooth / 0.5) // 2)
    if len(Q) > 2 * w + 1:
        k = np.ones(2 * w + 1) / (2 * w + 1)
        pad = np.concatenate([np.repeat(Q[:1], w, 0), Q, np.repeat(Q[-1:], w, 0)])
        Q = np.stack([np.convolve(pad[:, 0], k, "valid"), np.convolve(pad[:, 1], k, "valid")], -1)
        Q[0], Q[-1] = P[0], P[-1]
    seg = np.hypot(*np.diff(Q, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    u = np.arange(0.0, s[-1] + 1e-9, step)
    return np.stack([np.interp(u, s, Q[:, 0]), np.interp(u, s, Q[:, 1])], -1)


def rows_of(Q, L1, s0=0.0, max_steer=0.698):
    """Forward path rows (N, 7) from resampled points Q (N, 2)."""
    n = len(Q)
    d = np.gradient(Q, axis=0) if n > 1 else np.zeros((1, 2))
    yaw = np.array([_yaw_of(dx, dz) for dx, dz in d])
    dy = np.gradient(np.unwrap(yaw)) if n > 2 else np.zeros(n)
    ds = np.maximum(np.hypot(*d.T), 1e-6)
    steer = np.clip(np.arctan(L1 * dy / ds), -max_steer, max_steer)
    s = s0 + np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(Q, axis=0).T))])
    out = torch.zeros(n, 7)
    out[:, PX], out[:, PZ] = torch.tensor(Q[:, 0]), torch.tensor(Q[:, 1])
    out[:, PYAW], out[:, PHITCH], out[:, PSTEER] = torch.tensor(yaw), 0.0, torch.tensor(steer)
    out[:, PDIR], out[:, PS] = 1.0, torch.tensor(s)
    return out


def _append(a, b):
    if a is None:
        return b
    b = b.clone()
    b[:, PS] += float(a[-1, PS]) - float(b[0, PS])
    return torch.cat([a, b[1:]])


# ---- swept-footprint check of the whole route, with local repairs ------------------------------------------------
def simulate(path, params, state0, speed=0.8, dt=0.2):
    """Drive `path` in the kinematic model with the route Tracker (as deploy.route_drive does, at `speed`): returns
    (states (M, 6), row index (M,) the tracker was at, deviation m (M,) of the tractor axle on forward legs)."""
    tr = Tracker([path], params)
    st = torch.as_tensor(state0, dtype=torch.float32).reshape(1, 6).clone()
    states, rows, devs = [], [], []
    n = int(2.5 * float(path[-1, PS]) / (speed * dt)) + 200
    for _ in range(n):
        steer, d, done = tr.step(st, torch.tensor([0.1]))
        if bool(done[0]):
            break
        st = K.advance(st, torch.tensor([speed * int(d[0])], dtype=torch.float32), steer, params, dt)
        i = tr.idx[0]
        states.append(st[0].clone())
        rows.append(i)
        devs.append(float((st[0, :2] - path[i, :2]).norm()) if int(path[i, PDIR]) > 0 else 0.0)
    if not states:
        return st.clone(), torch.zeros(1, dtype=torch.long), torch.zeros(1)
    return torch.stack(states), torch.tensor(rows), torch.tensor(devs)


def check(sc, params, path, state0, margin=0.2, max_dev=1.2):
    """(first failing simulated step or None, states, rows, reason): swept footprints (tractor + trailer with the
    simulated off-tracking) against the yard polygon, box lines, cones and obstacles (lofisim.route.blocked), and
    tracking deviation (> max_dev m makes deploy.route_drive replan)."""
    states, rows, devs = simulate(path, params, state0)
    bad = blocked(sc, states[:, :4], params, margin) | (devs > max_dev)
    if not bool(bad.any()):
        return None, states, rows, None
    k = int(torch.nonzero(bad)[0])
    why = "footprint" if bool(blocked(sc, states[k:k + 1, :4], params, margin)[0]) else f"{float(devs[k]):.1f} m off"
    return k, states, rows, why


def clear_row(sc, params, path, i, margin, back_m=4.0):
    """First forward row >= i whose pose and the `back_m` m of path before it are clear (a valid planner goal with a
    free lined-up approach), or None (then the repair aims at the route's goal)."""
    poses = torch.cat([path[:, :3], torch.zeros(path.shape[0], 1)], 1)
    bad = blocked(sc, poses, params, margin)
    s = path[:, PS]
    for j in range(i, path.shape[0]):
        if int(path[j, PDIR]) <= 0 or bool(bad[j]):
            continue
        lo = int(torch.searchsorted(s.contiguous(), s[j] - back_m))
        if not bool(bad[lo:j + 1].any()):
            return j
    return None


def verify_and_repair(sc, params, path, state0, goal, cfg, back=15.0, ahead=20.0, max_repairs=5, deadline=None):
    """Check the route's swept footprint in simulation; replan each failing stretch with lofisim's planner (from the
    simulated state `back` m before the failure to the route pose `ahead` m after it, wider on a second try) and
    splice it in. Returns (path or None, info)."""
    info = {"repairs": [], "checked": 0}
    for _ in range(max_repairs + 1):
        k, states, rows, why = check(sc, params, path, state0)
        info["checked"] = int(states.shape[0])
        if k is None:
            info["status"] = "ok"
            return path, info
        s_bad = float(path[int(rows[k]), PS])
        fixed = False
        for scale in (1.0, 2.0, 3.0):  # wider windows give the planner room (an S around a parked trailer)
            s_a, s_b = s_bad - back * scale, s_bad + ahead * scale
            ka = int(torch.nonzero(path[rows, PS] >= s_a)[0]) if bool((path[rows, PS] >= s_a).any()) else 0
            ka = min(ka, k)
            sa = states[ka]
            i_a = int(rows[ka])
            i_b = None if s_b >= float(path[-1, PS]) - 1.0 else \
                clear_row(sc, params, path, int(torch.searchsorted(path[:, PS].contiguous(), torch.tensor(s_b))),
                          cfg.margin)
            if i_b is None:
                g = goal
            else:
                g = torch.tensor([float(path[i_b, PX]), float(path[i_b, PZ]), float(path[i_b, PYAW]), 0.0])
            fix, pl = _plan(sc, params, cfg, sa[:4].clone(), g, float(sa[K.STEER]), deadline)
            info["repairs"].append({"at_m": round(s_bad, 1), "why": why, "window_m": [round(s_a, 1), round(s_b, 1)],
                                    "status": pl.last_status, "s": round(pl.last_time, 1)})
            if fix is None:
                continue
            new = _append(path[:i_a + 1], fix)
            if i_b is not None:
                new = _append(new, path[i_b:])
            path = new
            fixed = True
            break
        if not fixed:
            info["status"] = f"blocked at {s_bad:.0f} m ({why})"
            return None, info
    info["status"] = "too many repairs"
    return None, info


def _plan(sc, params, cfg, start, goal, steer0=0.0, deadline=None):
    c = cfg if deadline is None else replace(cfg, time_cap=max(1.0, min(cfg.time_cap or 1e9,
                                                                        deadline - time.monotonic())))
    pl = Planner(sc, params, c, goal=goal)
    return pl.plan(start, steer0), pl


def _pose_on(Q, j, look=4):
    k = min(j + look, len(Q) - 1)
    jj = max(0, k - look) if k == len(Q) - 1 else j
    return torch.tensor([Q[j, 0], Q[j, 1], _yaw_of(*(Q[k] - Q[jj])), 0.0], dtype=torch.float32)


def plan_two_stage(sc, params, start, goal, cfg=None, finish=35.0, min_far=60.0, smooth=8.0, clear=2.2,
                   turn_clear=16.0, deadline=None):
    """(path or None, info). start / goal (4,) scenario-frame x, z, yaw, hitch. (None, info['status'] == 'near')
    when the start is within min_far m of the goal (use the plain planner).

    A truck facing away from the corridor first drives forward (the corridor search may not use the half disc
    behind it) to the nearest place with turn_clear m of clearance (a wide junction or a lot), turns there with the
    planner, then follows the corridor."""
    t0 = time.monotonic()
    cfg = cfg or RouteConfig(time_cap=15.0)
    start = torch.as_tensor(start, dtype=torch.float32)
    goal = torch.as_tensor(goal, dtype=torch.float32)
    info = {"stages": []}
    if float(torch.hypot(*(start[:2] - goal[:2]))) < min_far:
        info["status"] = "near"
        return None, info
    g2 = Grid2(sc, 1.0, clear)
    gyaw = float(goal[2])
    approach = (float(goal[0]) + 10.0 * math.sin(gyaw), float(goal[1]) + 10.0 * math.cos(gyaw))
    sxy = (float(start[0]), float(start[1]))
    cpts = corridor(sc, sxy, approach, grid=g2)
    info["grid_s"] = round(time.monotonic() - t0, 2)
    if cpts is None or len(cpts) < 4:
        info["status"] = "no_corridor"
        return None, info
    L1 = float(params.L1.reshape(-1)[0])
    ms = float(params.max_steer.reshape(-1)[0])
    Q = smooth_resample(cpts, smooth)
    s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(Q, axis=0).T))])
    if s[-1] <= finish + 10.0:
        info["status"] = "near"
        return None, info
    path = None
    k = int(np.searchsorted(s, min(10.0, s[-1] / 4)))
    if abs(math.remainder(float(start[2]) - _yaw_of(*(Q[k] - Q[0])), 2 * math.pi)) > math.radians(70):
        # facing away: forward to a turning place, turn there, then the corridor from there
        okf = g2.behind_mask(sxy[0], sxy[1], float(start[2]))
        sc0 = g2.cell(sxy, okf)
        far = 20.0

        def wide(c):
            x, z = g2.xy(c)
            return g2.clr[c] >= turn_clear and math.hypot(x - sxy[0], z - sxy[1]) >= far
        cells = None if sc0 is None else g2.search(sc0, None, okf, wide)
        if cells is None:
            info["status"] = "facing_away_no_turning_place"
            return None, info
        A = smooth_resample([sxy] + [g2.xy(c) for c in cells], smooth)
        path = rows_of(A, L1, max_steer=ms)
        info["stages"].append({"stage": "forward to a turning place", "m": round(float(path[-1, PS]), 1)})
        spot = A[-1]
        cpts = corridor(sc, (float(spot[0]), float(spot[1])), approach, grid=g2)
        if cpts is None:
            info["status"] = "no_corridor_from_turning_place"
            return None, info
        Q = smooth_resample(cpts, smooth)
        s = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(Q, axis=0).T))])
        j0 = int(np.searchsorted(s, min(25.0, max(s[-1] - finish - 5.0, 1.0))))
        p1, pl = _plan(sc, params, cfg, torch.tensor([float(path[-1, PX]), float(path[-1, PZ]),
                                                      float(path[-1, PYAW]), 0.0]), _pose_on(Q, j0),
                       float(path[-1, PSTEER]), deadline)
        info["stages"].append({"stage": "turn", "status": pl.last_status, "s": round(pl.last_time, 1)})
        if p1 is None:
            info["status"] = "turn_failed"
            return None, info
        path = _append(path, p1)
        j0 = int(np.argmin(np.hypot(*(Q - p1[-1, :2].numpy()).T)))
    else:
        j0 = 0
    pre, p2 = path, None
    for fin in (finish, finish + 20.0, finish + 40.0):  # a longer finish leaves the planner room to turn in the lot
        if fin + 10.0 > s[-1] - s[j0]:
            break
        j_end = int(np.searchsorted(s, s[-1] - fin))
        path = pre
        if j_end > j0 + 4 or path is None:
            j_end = max(j_end, j0 + 4)
            seg = rows_of(Q[j0:j_end + 1], L1, max_steer=ms)
            if path is not None:
                seg[0, PX], seg[0, PZ] = path[-1, PX], path[-1, PZ]
            path = _append(path, seg)
        fstart = torch.tensor([float(path[-1, PX]), float(path[-1, PZ]), float(path[-1, PYAW]), 0.0])
        p2, pl = _plan(sc, params, cfg, fstart, goal, float(path[-1, PSTEER]), deadline)
        info["stages"].append({"stage": "into the lot", "finish_m": fin, "corridor_m": round(float(s[j_end] - s[j0]), 1),
                               "status": pl.last_status, "s": round(pl.last_time, 1)})
        if p2 is not None:
            break
    if p2 is None:
        info["status"] = "no_finish"
        return None, info
    path = _append(path, p2)
    # the swept footprint of the whole route in simulation (real off-tracking of the trailer), repaired locally
    state0 = torch.cat([start, torch.zeros(2)])
    path, ver = verify_and_repair(sc, params, path, state0, goal, cfg, deadline=deadline)
    info["verify"] = ver
    if path is None:
        info["status"] = "corridor_blocked"
        return None, info
    info.update(status="ok", plan_s=round(time.monotonic() - t0, 2), length_m=round(float(path[-1, PS]), 1))
    return path, info
