"""Dock from anywhere: success of a steering policy from start poses spread over the whole yard.

    uv run python -m rl.expert.anywhere --expert data/models/deploy/expert.ts --n 4096
    uv run python -m rl.expert.anywhere --expert planner --position 18,18 --png out.png
    uv run python -m rl.expert.anywhere --route --n 128 --png out.png              route to the handoff, then expert
    uv run python -m rl.expert.anywhere --build-sweeps                             handoff sweep library (lofisim.sweeps)
    uv run python -m rl.expert.anywhere --obstacles 6 --n 256 --png obst.png       random static obstacles

Starts: tractor rear axle uniform in the yard, tractor yaw uniform in (-pi, pi], hitch uniform in +-hitch, the rig
fully inside the yard with --margin m of clearance to the yard line and the cones, the trailer rear not yet in
the box. C1 (trailer swing relative to the spec's fixed start yaw) has no meaning from an arbitrary start, so it
counts as crossed at the first step; success = C3 (stopped, straight and centred in the box). Speed and
direction come from lofisim's scripted HumanSpeed rule (as in deploy.expert); --position lo,hi turns on its
forward positioning before the first reverse.

--obstacles N: each start gets its own random layout of 0..N obstacles (parked 53 ft trailers, 40/20 ft
containers, dumpsters, poles; a fraction --near-slot beside the box / near its mouth; never over the box), starts
keep --margin m from them, and three modes run on the same starts: none (no obstacles), default (route to the spec
start; the expert's sweep may hit something) and sweeps (lofisim.route.plan_docking: a handoff whose simulated
expert sweep is clear). Reported: success, obstacle contact (route / dock phase), no route (planner status).
"""
import argparse
import json
import math

import torch

from lofisim import kinematics as K
from lofisim import scenario as S

from .evaluate import FAIL_NAMES, policy_from, scenario_ranges


def sample_starts(env, n, gen, hitch=0.1, margin=0.5, tries=40):
    """(n, 6) start states inside the yard (scenario frame). Rejection sampling with the env's own params."""
    sc, p, dev = env.sc, env.params, env.device
    lo, hi = sc.polygon.min(0).values, sc.polygon.max(0).values
    out = torch.zeros(n, 6, device=dev)
    need = torch.ones(n, dtype=torch.bool, device=dev)
    for _ in range(tries):
        xz = lo + (hi - lo) * torch.rand(n, 2, device=dev, generator=gen)
        yaw = (2 * torch.rand(n, device=dev, generator=gen) - 1) * math.pi
        h = (2 * torch.rand(n, device=dev, generator=gen) - 1) * hitch
        s = torch.stack([xz[:, 0], xz[:, 1], yaw, h, torch.zeros_like(h), torch.zeros_like(h)], -1)
        rects = sc.rects(s, p)
        err = sc.trailer_errors(s, p)
        ok = ~S.outside_yard(sc, rects) & (S.clearance(sc, rects) > margin) & (err["depth"] < -2.0)
        if margin > 0:  # keep margin to the yard line too
            ok &= S.outside_yard(sc, rects_grown(sc, s, p, margin)).logical_not()
        take = need & ok
        out = torch.where(take[:, None], s, out)
        need &= ~take
        if not bool(need.any()):
            break
    return out, ~need


# ---- random obstacle layouts -----------------------------------------------------------------------------
# (kind, weight, shape): realistic yard objects. Rects: half length, half width (m); circles: radius range.
OBSTACLE_KINDS = (("trailer", 0.35, ("rect", 8.1, 1.3)),      # parked 53 ft trailer, 2.6 x 16.2 m
                  ("container40", 0.15, ("rect", 6.1, 1.22)),  # 40 ft container 12.2 x 2.44 m
                  ("container20", 0.15, ("rect", 3.03, 1.22)),  # 20 ft container 6.06 x 2.44 m
                  ("pole", 0.25, ("circle", 0.15, 0.4)),       # light pole / bollard
                  ("dumpster", 0.10, ("rect", 1.0, 0.9)))


def sample_layout(sc, rng, n_max=6, near_slot=0.3, box_margin=0.5, tries=200):
    """List of 0..n_max obstacle dicts (scenario frame). Each centre inside the yard; none overlapping the dock box
    grown by box_margin (cones included) or another obstacle. A fraction near_slot is placed near the box mouth
    (neighbouring parked trailers/containers parallel to the box, poles near the opening): the hard cases."""
    import random  # noqa: F401  (rng is a random.Random)
    n = rng.randint(0, n_max)
    out = []
    w, D = sc.box_width / 2, sc.box_depth
    box = torch.tensor([[*(sc.box_center + D / 2 * sc.into).tolist(), sc.into_yaw, D / 2 + box_margin,
                         w + box_margin]])
    lo, hi = sc.polygon.min(0).values.tolist(), sc.polygon.max(0).values.tolist()
    for _ in range(n):
        for _ in range(tries):
            kind = rng.choices(OBSTACLE_KINDS, weights=[k[1] for k in OBSTACLE_KINDS])[0]
            shape = kind[2]
            near = rng.random() < near_slot
            if near:
                if shape[0] == "rect":  # parallel to the box, beside it (a neighbouring dock) or across its mouth
                    side = rng.choice((-1, 1))
                    u = side * (w + shape[2] + rng.uniform(0.5, 5.0))
                    d = rng.uniform(-shape[1] - 2, D - shape[1])
                    yaw = sc.into_yaw + rng.choice((0.0, math.pi)) + rng.uniform(-0.1, 0.1)
                else:
                    u, d, yaw = rng.uniform(-12, 12), rng.uniform(-14, -1), 0.0
                c = sc.box_center + u * sc.right + d * sc.into
                c = c.tolist()
            else:
                c = [rng.uniform(lo[0], hi[0]), rng.uniform(lo[1], hi[1])]
                yaw = rng.uniform(-math.pi, math.pi) if rng.random() < 0.5 else rng.choice((0.0, math.pi / 2))
            o = ({"type": "rect", "center": c, "yaw": yaw, "half_length": shape[1], "half_width": shape[2]}
                 if shape[0] == "rect" else {"type": "circle", "center": c, "radius": rng.uniform(*shape[1:])})
            o["kind"] = kind[0]
            trial = copy_sc(sc, out + [o])
            if not bool(S.in_polygon(torch.tensor(c), sc.polygon)):
                continue
            if float(S.obstacle_clearance(trial, box[None])[0]) <= 0:
                continue
            if out and _overlaps(o, out):
                continue
            out.append(o)
            break
    return out


def copy_sc(sc, obstacles):
    import copy
    t = copy.copy(sc)
    t.spec = dict(sc.spec)
    t.obstacle_rects, t.obstacle_circles = S.obstacle_tensors(obstacles)
    return t


def _overlaps(o, others, gap=0.5):
    """o (grown by gap) overlaps any of others."""
    def rect(q, g=0.0):
        if q["type"] == "rect":
            return torch.tensor([[*q["center"], q["yaw"], q["half_length"] + g, q["half_width"] + g]])
        r = q["radius"] + g
        return torch.tensor([[*q["center"], 0.0, r, r]])
    a = rect(o, gap)
    return any(float(S.rect_rect_clearance(a, rect(q))[0, 0]) <= 0 for q in others)


def rects_grown(sc, s, p, m):
    """Footprints grown by m on every side (yard-margin check)."""
    r = sc.rects(s, p)
    c = r.mean(-2, keepdim=True)
    d = r - c
    n = d.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    return c + d * (1 + m / n)


@torch.no_grad()
def run(adapter, policy, starts):
    env = adapter.env
    env.auto_reset = False
    adapter.reset()
    env.sc.spec["checkpoints"]["C1"]["min_yaw_change"] = -10.0  # crossed at once from any start
    env.state = starts.clone()
    env.human.start = starts[:, :2].clone()
    env._snapshot(torch.ones(env.B, dtype=torch.bool, device=env.device), torch.zeros_like(env.gear))
    obs = adapter._cat(env._obs())
    B, d = env.B, env.device
    done = torch.zeros(B, dtype=torch.bool, device=d)
    out = {k: torch.zeros(B, device=d) for k in ("success", "failure", "time", "pullups", "rescues", "cp")}
    for _ in range(int(env.sc.spec["failure"]["time_limit_s"] / env.dt) + 1):
        s = adapter.step(policy(adapter, obs).reshape(B, 1))
        info = adapter.last_info
        fin = (s.terminated | s.truncated) & ~done
        for k, v in (("success", info["success"]), ("failure", info["failure"]), ("time", info["time"]),
                     ("pullups", info["pullups"]), ("rescues", info.get("rescues", info["pullups"] * 0)),
                     ("cp", info["checkpoint"])):
            out[k] = torch.where(fin, v.float(), out[k])
        done |= fin
        obs = s.obs
        if bool(done.all()):
            break
    return out


# ---- sweep library (obstacles near the slot) ---------------------------------------------------------------
def candidate_poses(spec, xs=None, zs=None, yaws_deg=(-30, -20, -10, 0, 10, 20, 30)):
    """(K, 4) handoff candidates: row 0 = the spec start, then a grid of rear-axle positions around it (same side
    of the box) and headings around the start heading, all with a straight trailer."""
    st = spec["start"]
    x0, z0 = st["tractor_rear_axle"]
    xs = xs if xs is not None else [x0 + d for d in range(-18, 16, 3)]
    zs = zs if zs is not None else [z0 + d for d in range(-14, 14, 3)]
    rows = [[x0, z0, st["tractor_yaw"], st["hitch"]]]
    rows += [[x, z, st["tractor_yaw"] + math.radians(y), 0.0] for x in xs for z in zs for y in yaws_deg
             if (x, z, y) != (x0, z0, 0)]
    return torch.tensor(rows)


@torch.no_grad()
def sweep_rollouts(adapter, policy, starts, grid, every=1, fill_every=10):
    """Run the expert from starts (B, 6); per env the set of grid cells its footprints covered (B, cells) bool,
    plus run()'s outputs."""
    from lofisim.route import footprint_points
    env = adapter.env
    env.auto_reset = False
    adapter.reset()
    env.sc.spec["checkpoints"]["C1"]["min_yaw_change"] = -10.0
    env.state = starts.clone()
    env.human.start = starts[:, :2].clone()
    env._snapshot(torch.ones(env.B, dtype=torch.bool, device=env.device), torch.zeros_like(env.gear))
    obs = adapter._cat(env._obs())
    B, d = env.B, env.device
    cells = torch.zeros(B, grid.nx * grid.nz, dtype=torch.bool)
    rows = torch.arange(B)

    def mark(active, interior=False):
        r = env.sc.rects(env.state, env.params)[active].cpu()
        if r.shape[0] == 0:
            return
        pts = footprint_points(r, 0.2, interior).reshape(r.shape[0], -1, 2)
        idx = grid.index(pts)
        b = rows[active.cpu()][:, None].expand_as(idx)
        good = idx >= 0
        cells[b[good], idx[good]] = True

    done = torch.zeros(B, dtype=torch.bool, device=d)
    out = {k: torch.zeros(B, device=d) for k in ("success", "failure", "time", "pullups", "rescues", "cp")}
    mark(~done, True)
    for step in range(int(env.sc.spec["failure"]["time_limit_s"] / env.dt) + 1):
        s = adapter.step(policy(adapter, obs).reshape(B, 1))
        info = adapter.last_info
        fin = (s.terminated | s.truncated) & ~done
        for k, v in (("success", info["success"]), ("failure", info["failure"]), ("time", info["time"]),
                     ("pullups", info["pullups"]), ("rescues", info.get("rescues", info["pullups"] * 0)),
                     ("cp", info["checkpoint"])):
            out[k] = torch.where(fin, v.float(), out[k])
        if step % every == 0:
            mark(~done, step % fill_every == 0)
        mark(fin, True)
        done |= fin
        obs = s.obs
        if bool(done.all()):
            break
    return cells, out


def arrival_noise(n, gen, pos=1.0, hitch=0.28, couple=0.7, yaw=0.08):
    """(n, 4) handoff errors like the route tracker's (measured on 128 routes: p95 |dyaw| 11 deg, |hitch| 14 deg,
    tractor mid-turn with the trailer nearly aligned: dyaw ~ -0.7 hitch): position uniform +-pos m on each axis,
    hitch uniform +-hitch, tractor yaw = -couple * hitch + uniform +-yaw."""
    u = 2 * torch.rand(n, 4, generator=gen) - 1
    h = hitch * u[:, 3]
    return torch.stack([pos * u[:, 0], pos * u[:, 1], -couple * h + yaw * u[:, 2], h], -1)


@torch.no_grad()
def dock_from_poses(scenario, expert, layouts, poses, chunk=4096, seed=5, show=print, layout_obs=False, pairs=None):
    """Feasibility by search: the expert docks from every candidate set-up pose (poses (K, 4)) in every layout,
    with the obstacles in the env (HumanSpeed gear rule, randomized speeds). Returns (L, K) bool: success and the
    footprint never touched an obstacle."""
    from rl.adapter import DockAdapter
    L, K_ = len(layouts), poses.shape[0]
    jobs = pairs if pairs is not None else [(li, k) for li in range(L) for k in range(K_)]
    out = torch.zeros(L, K_, dtype=torch.bool)
    policy = None if layout_obs else policy_from(expert)
    for a0 in range(0, len(jobs), chunk):
        part = jobs[a0:a0 + chunk]
        n = len(part)
        ad = DockAdapter(n, rigs=True, ranges=scenario_ranges(scenario), speed="human", scenario=scenario,
                         seed=seed + a0)
        env = ad.env
        env.sc.set_batched_obstacles([layouts[li] for li, _ in part])
        pol = policy if policy is not None else layout_policy(expert, scenario, [layouts[li] for li, _ in part])
        st = torch.cat([poses[[k for _, k in part]], torch.zeros(n, 2)], 1)
        env.auto_reset = False
        ad.reset()
        env.sc.spec["checkpoints"]["C1"]["min_yaw_change"] = -10.0
        env.state = st.clone()
        env.human.start = st[:, :2].clone()
        env._snapshot(torch.ones(n, dtype=torch.bool), torch.zeros_like(env.gear))
        obs = ad._cat(env._obs())
        done = torch.zeros(n, dtype=torch.bool)
        good = torch.zeros(n, dtype=torch.bool)
        hit = S.obstacle_clearance(env.sc, env.sc.rects(env.state, env.params)) <= 0
        for _ in range(int(env.sc.spec["failure"]["time_limit_s"] / env.dt) + 1):
            s_ = ad.step(pol(ad, obs).reshape(n, 1))
            hit |= ~done & (S.obstacle_clearance(env.sc, env.sc.rects(env.state, env.params)) <= 0)
            fin = (s_.terminated | s_.truncated) & ~done
            good |= fin & ad.last_info["success"]
            done |= fin
            obs = s_.obs
            if bool(done.all()):
                break
        for j, (li, k) in enumerate(part):
            out[li, k] = bool(good[j] & ~hit[j])
        show(f"  feasibility: {a0 + n}/{len(jobs)} dockings")
    return out


def feasibility(a, show=print):
    """--feasibility EVAL_JSON: for the sweeps-mode starts with no clear handoff candidate, search for a docking:
    the expert from every candidate set-up pose (candidate_poses grid) in that layout, obstacles in the env; then
    the SlotPlanner (large node budget) from the start. Classifies dockable / undockable-by-our-methods."""
    from lofisim.route import RouteConfig, SlotPlanner
    res = json.loads(__import__("pathlib").Path(a.feasibility).read_text())
    envs = [e for e in res["sweeps_envs"] if e["status"] == "no_clear_handoff"]
    sc = S.load_scenario(a.scenario)
    poses = candidate_poses(sc.spec)
    layouts = [e["layout"] for e in envs]
    show(f"{len(envs)} starts without a clear handoff; {poses.shape[0]} set-up poses each")
    ok = dock_from_poses(a.scenario, a.expert, layouts, poses, show=show)
    p = K.ParamRanges.nominal(sc.spec["rig"]).sample(1, "cpu")
    out = []
    for e, row in zip(envs, ok):
        s2 = S.load_scenario(a.scenario)
        s2.set_obstacles(e["layout"])
        sp = SlotPlanner(s2, p, RouteConfig(max_nodes=a.nodes))
        path = sp.plan(torch.tensor(e["start"]))
        out.append({"i": e["i"], "expert_poses_ok": int(row.sum()), "slot_planner": sp.last_status,
                    "dockable": bool(row.any()) or path is not None, "layout": e["layout"], "start": e["start"],
                    "ok_poses": poses[row].tolist()[:20]})
        show(f"  #{e['i']}: expert docks cleanly from {int(row.sum())} set-up poses; slot planner {sp.last_status}")
    n = len(out)
    summary = {"n": n, "dockable_by_expert": sum(o["expert_poses_ok"] > 0 for o in out),
               "dockable_by_slot_planner": sum(o["slot_planner"] == "ok" for o in out),
               "undockable_by_our_methods": sum(not o["dockable"] for o in out)}
    show(json.dumps(summary))
    if a.png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        bad = [o for o in out if not o["dockable"]][:6] + [o for o in out if o["dockable"]][:6]
        fig, axs = plt.subplots(3, 4, figsize=(16, 10), squeeze=False)
        for ax in axs.flat:
            ax.axis("off")
        poly = sc.polygon
        for ax, o in zip(axs.flat, bad):
            ax.axis("on")
            ax.fill(poly[:, 0], poly[:, 1], color="#f4f4f4", ec="#999")
            for seg in S.box_lines(sc):
                ax.plot(seg[:, 0], seg[:, 1], color="#555")
            draw_obstacles(ax, o["layout"], fc="#8c564b", ec="k", alpha=.8)
            q = o["start"]
            ax.quiver([q[0]], [q[1]], [-math.sin(q[2])], [-math.cos(q[2])], color="#1f77b4", scale=12, width=.012)
            for pp in o["ok_poses"]:
                ax.quiver([pp[0]], [pp[1]], [-math.sin(pp[2])], [-math.cos(pp[2])], color="#2ca02c", scale=25,
                          width=.006)
            ax.set_title(f"#{o['i']} {'dockable' if o['dockable'] else 'UNDOCKABLE (our methods)'}", fontsize=9)
            ax.set_aspect("equal")
        fig.tight_layout()
        fig.savefig(a.png, dpi=100)
    return {"summary": summary, "layouts": out}


def build_sweeps(scenario, expert, out=None, rollouts=16, chunk=4096, seed=3, noise=(1.0, 0.28, 0.7, 0.08),
                 poses=None, show=print):
    """Simulate the expert from every candidate handoff pose (rollouts each, randomized speed/timing as in
    scenario_ranges, handoff error from arrival_noise(*noise)) and save a lofisim.route.Sweeps."""
    import time

    from lofisim.route import Grid, Sweeps, default_sweeps_path, layout_key
    from rl.adapter import DockAdapter
    sc = S.load_scenario(scenario)
    poses = candidate_poses(sc.spec) if poses is None else poses
    K_ = poses.shape[0]
    grid = Grid.around(sc.polygon)
    policy = policy_from(expert)
    gen = torch.Generator().manual_seed(seed)
    starts = poses.repeat_interleave(rollouts, 0)
    nz = arrival_noise(starts.shape[0], gen, *noise)
    nz[:1] = 0  # one rollout exactly at the spec start
    starts = torch.cat([starts + nz, torch.zeros(starts.shape[0], 2)], 1)
    succ = torch.zeros(starts.shape[0])
    union = [torch.zeros(grid.nx * grid.nz, dtype=torch.bool) for _ in range(K_)]
    t0 = time.time()
    for a in range(0, starts.shape[0], chunk):
        st = starts[a:a + chunk]
        ad = DockAdapter(st.shape[0], rigs=True, ranges=scenario_ranges(scenario), speed="human", scenario=scenario,
                         seed=seed + a)
        cells, o = sweep_rollouts(ad, policy, st, grid)
        ok = o["success"].cpu() > 0
        succ[a:a + st.shape[0]] = ok.float()
        for i in torch.nonzero(ok).flatten().tolist():
            k = (a + i) // rollouts
            union[k] |= cells[i]
        show(f"  {a + st.shape[0]}/{starts.shape[0]} rollouts, {time.time() - t0:.0f} s")
    success = succ.reshape(K_, rollouts).mean(1)
    sw = Sweeps(poses, success, [torch.nonzero(u).flatten().int() for u in union], grid,
                {"layout_key": layout_key(sc.spec), "scenario": str(scenario), "expert": str(expert),
                 "rollouts": rollouts, "noise": list(noise), "built": time.strftime("%Y-%m-%dT%H:%M:%S")})
    path = out or default_sweeps_path(sc.spec)
    sw.save(path)
    show(f"sweeps: {K_} candidates, {int((success >= 0.95).sum())} with success >= 0.95, spec start "
         f"{float(success[0]):.2f}; wrote {path}")
    return sw, path


_SWEEPS = {}


def layout_policy(expert, scenario, layouts):
    """Policy for experts trained on lofisim.multi (expert_v3): appends the 7 LAYOUT_OBS columns (static room per
    env layout, live obstacle and yard clearance) to the 25-column adapter observation. Only for one adapter
    whose envs follow `layouts` in order (phase-2 adapters use the plain obs: see note in evaluate_obstacles)."""
    import copy

    from lofisim.multi import LayoutObs, yard_clearance_b
    from rl.export import load_expert_batched
    f = load_expert_batched(expert)
    n_in = 32
    if str(expert).endswith(".ts"):
        extra = {"spec.json": ""}
        torch.jit.load(expert, map_location="cpu", _extra_files=extra)
        n_in = len(json.loads(extra["spec.json"])["keys"])
    elif str(expert).endswith(".pt"):
        n_in = torch.load(expert, map_location="cpu", weights_only=True)["obs_dim"]
    base = S.load_scenario(scenario).spec
    statics = []
    for lay in layouts:
        sp = copy.deepcopy(base)
        sp["obstacles"] = lay
        statics.append(LayoutObs(sp).static)
    statics = torch.stack(statics)

    has_dir = False
    if str(expert).endswith(".ts"):
        has_dir = bool(json.loads(extra["spec.json"]).get("direction"))
        mod = torch.jit.load(expert, map_location="cpu") if has_dir else None

    def feats(adapter, obs):
        env = adapter.env
        st = statics if statics.shape[0] == env.B else statics[getattr(adapter, "layout_rows", slice(None))]
        rects = env.sc.rects(env.state, env.params)
        oc = S.obstacle_clearance(env.sc, rects) if env.sc.has_obstacles else rects.new_full((env.B,), torch.inf)
        yc = yard_clearance_b(rects, env.sc.polygon[None].expand(env.B, -1, -1))
        x = torch.cat([obs, st, (oc.clamp(-1, 5) / 5)[:, None], (yc.clamp(0, 10) / 10)[:, None]], -1)
        if n_in > 32:  # expert_v4: + lofisim.rays features
            from lofisim.rays import scenario_ray_features
            x = torch.cat([x, scenario_ray_features(env.sc, env.state, env.params)], -1)
        return x

    def pol(adapter, obs):
        return f(feats(adapter, obs))
    if has_dir:  # expert_v4b: its own forward / stop / reverse choice (run_route uses it while docking)
        pol.direction = lambda adapter, obs: mod.direction(feats(adapter, obs).cpu()).to(obs.device)
    return pol


def _plan_one(job):
    scenario, start, prow, cfg, *rest = job
    torch.set_num_threads(1)
    from lofisim.route import Planner, Sweeps, plan_docking, plan_slot
    sc = S.load_scenario(scenario)
    p = K.Params(**{k: torch.tensor([v]) for k, v in prow.items()})
    if not rest:  # the original API: path or None
        return Planner(sc, p, cfg).plan(torch.tensor(start))
    obstacles, sweeps_path, kw = rest
    sc.set_obstacles(obstacles)
    sw = None
    if sweeps_path:
        if sweeps_path not in _SWEEPS:
            _SWEEPS[sweeps_path] = Sweeps.load(sweeps_path)
        sw = _SWEEPS[sweeps_path]
    kw = dict(kw)
    cands = kw.pop("cands", None)
    if cands is not None:  # online-searched set-up poses (the expert docked from them in this layout)
        from lofisim.route import Grid
        c = torch.tensor(cands, dtype=torch.float32).reshape(-1, 4)
        sw = Sweeps(c, torch.ones(c.shape[0]), [torch.zeros(0, dtype=torch.int32)] * c.shape[0],
                    Grid(0.0, 0.0, 1.0, 1, 1), {})
        kw["min_success"], kw["sweep_margin"] = 0.0, -1e9
    if kw.pop("slot_only", False):
        return plan_slot(sc, p, torch.tensor(start), sw, cfg, kw.get("slot_tries", 6), kw.get("slot_nodes", 15000),
                         0.0, "aborted")
    return plan_docking(sc, p, torch.tensor(start), sw, cfg, **kw)


def online_search(a, plans, starts, params, layouts, sweeps_path, cfg, show=print, top=48):
    """Starts without a clear handoff candidate: simulate the docking expert from the library candidates with the
    largest sweep clearance in that very layout (obstacles in the env), then route to the poses it docked from
    cleanly. Returns (plans, number of starts searched)."""
    from lofisim.route import Sweeps
    todo = [b for b, pl in enumerate(plans) if pl.path is None and pl.status in ("no_clear_handoff", "no_route")]
    if not todo:
        return plans, 0
    sw = Sweeps.load(sweeps_path)
    sc = S.load_scenario(a.scenario)
    pairs, cand = [], {}
    for j, b in enumerate(todo):
        sc.set_obstacles(layouts[b])
        clr = sw.clearance(sc)
        good = torch.nonzero(sw.success >= a.min_success).flatten()
        order = good[torch.argsort(clr[good], descending=True)][:top].tolist()
        cand[b] = order
        pairs += [(j, k) for k in order]
    show(f"online search: {len(todo)} starts x <= {top} set-up poses = {len(pairs)} simulated dockings")
    ok = dock_from_poses(a.scenario, a.expert, [layouts[b] for b in todo], sw.poses, pairs=pairs,
                         layout_obs=a.layout_obs, show=lambda *_: None)
    per = {}
    for j, b in enumerate(todo):
        good = [k for k in cand[b] if bool(ok[j, k])]
        if good:
            per[b] = {"cands": sw.poses[good[:a.max_tries]].tolist()}
    if per:
        idx = sorted(per)
        p2 = K.Params(**{f: getattr(params, f)[idx] for f in params.__dataclass_fields__})
        new = plan_all(a.scenario, starts[idx], p2, a.workers, cfg, [layouts[b] for b in idx], None,
                       {"max_tries": a.max_tries}, {j: per[b] for j, b in enumerate(idx)})
        for b, pl in zip(idx, new):
            pl.tried = plans[b].tried + [("online", pl.status, 0.0)] + pl.tried
            if pl.path is not None:
                plans[b] = pl
            else:
                plans[b].tried = pl.tried
    return plans, len(todo)


def plan_all(scenario, starts, params, workers=14, cfg=None, layouts=None, sweeps=None, dock_kw=None, per_kw=None):
    """One route per start (lofisim.route), in parallel processes. Without layouts: paths (None where no route).
    With layouts (one obstacle list per start): lofisim.route.DockPlan per start (sweeps = path of a Sweeps library
    for the handoff fallback, or None for the spec start only)."""
    import dataclasses
    import multiprocessing as mp

    from lofisim.route import RouteConfig
    cfg = cfg or RouteConfig()
    names = [f.name for f in dataclasses.fields(params)]
    jobs = [(scenario, starts[b, :4].tolist(), {k: float(getattr(params, k)[b]) for k in names}, cfg)
            for b in range(starts.shape[0])]
    if layouts is not None:
        jobs = [(*j, layouts[b], None if sweeps is None else str(sweeps),
                 {**(dock_kw or {}), **((per_kw or {}).get(b) or {})}) for b, j in enumerate(jobs)]
    with mp.get_context("spawn").Pool(workers) as pool:
        return pool.map(_plan_one, jobs, chunksize=1)


class RouteSpeed:
    """Wraps the env's HumanSpeed: envs still routing take the tracker's direction, the rest the scripted rule."""

    def __init__(self, inner, B, device):
        self.inner = inner
        self.routing = torch.zeros(B, dtype=torch.bool, device=device)
        self.dir = torch.zeros(B, dtype=torch.long, device=device)
        self.hold = torch.zeros(B, dtype=torch.bool, device=device)      # guard: stop now
        self.closing = torch.zeros(B, dtype=torch.bool, device=device)   # slot plans: closed-loop reverse-in
        self.close_dir = torch.zeros(B, dtype=torch.long, device=device)
        self.use_pol = torch.zeros(B, dtype=torch.bool, device=device)  # expert_v4b direction while docking
        self.pol_dir = torch.zeros(B, dtype=torch.long, device=device)

    def reset(self, mask, fresh):
        self.inner.reset(mask, fresh)

    def __call__(self):
        if bool((self.use_pol & (self.pol_dir == 1)).any()):  # expert_v4b: the head only STARTS a pull-up; the
            #   scripted rule decides how long it lasts (rl.expert.teacher_search.TriggerOverride; full override
            #   aborted pull-ups early and dithered)
            h = self.inner
            while not hasattr(h, "pos_dist") and hasattr(h, "inner"):  # the HumanSpeed under any wrappers
                h = h.inner
            go = self.use_pol & (self.pol_dir == 1) & ~h.pulling & ~h.positioning
            h.start = torch.where(go[:, None], h.env.state[:, :2], h.start)
            h.by_hitch = h.by_hitch & ~go
            h.pulling = h.pulling | go
        inner = self.inner()
        out = torch.where(self.routing, self.dir, torch.where(self.closing, self.close_dir, inner))
        return torch.where(self.hold, 0, out)

    def __getattr__(self, k):
        return getattr(self.inner, k)


@torch.no_grad()
def run_route(adapter, policy, starts, paths, goals=None, closure_rows=None, guard=False, guard_gap=0.1,
              closure="law", guard_max_pulls=3):
    """Route (tracker) to the handoff pose, then the expert backs in. Returns per-env results. goals: (B, 4)
    handoff poses (default: the spec start). Obstacle contact (env.sc obstacles, per env if batched) is tracked
    per phase: obst_route / obst_dock = 1 if the footprint touched an obstacle, min_obst = closest approach (m).
    closure_rows: per env None (handoff plan) or the row where a slot plan's reverse-in starts: the tracker drives
    up to it, then lofisim.route.closure_steer reverses into the box (closed loop) instead of the expert.
    guard: True / "stop": stop an env whose predicted obstacle clearance at standstill (closing rate x stopping
    time) falls below guard_gap; it ends "aborted" (out["aborted"], out["abort_state"]) so the caller can re-plan.
    "recover": while docking and backing toward an obstacle, command a pull-up instead (the env's HumanSpeed
    pull-forward, a penalty, not a failure; out["guard_pullups"]); stop as above after guard_max_pulls of them or
    when the approach is not a reverse."""
    from lofisim.route import Tracker, closure_steer
    env = adapter.env
    closure_rows = closure_rows or [None] * len(paths)
    slot = torch.tensor([r is not None for r in closure_rows], device=env.device)
    if closure == "law":  # the tracker drives up to the closure, closure_steer reverses in
        paths = [p if r is None or p is None else p[:r + 1] for p, r in zip(paths, closure_rows)]
    env.auto_reset = False
    keep = K.Params(**{f: getattr(env.params, f).clone() for f in env.params.__dataclass_fields__})
    adapter.reset()
    env.params = keep  # the params the routes were planned with (reset draws new ones)
    env.state = starts.clone()
    env.gear = torch.ones_like(env.gear)  # routes start driving forward or reverse; the gear logic shifts
    B, d = env.B, env.device
    speed = RouteSpeed(env.human, B, d)
    env.human = speed
    tr = Tracker(paths, env.params)
    routing = ~tr.done.to(d)
    speed.routing = routing.clone()
    no_route = tr.done.clone().to(d)
    route_t = torch.zeros(B, device=d)
    out = {k: torch.zeros(B, device=d) for k in ("success", "failure", "time", "pullups", "rescues", "cp",
                                                 "handoff_err", "route_time", "route_enc", "obst_route", "obst_dock",
                                                 "handoff_dyaw", "handoff_hitch")}
    out["min_obst"] = torch.full((B,), float("inf"), device=d)
    out["aborted"] = torch.zeros(B, device=d)
    out["abort_state"] = torch.zeros(B, 6, device=d)
    prev_oc = torch.full((B,), float("inf"), device=d)
    guard_pulls = torch.zeros(B, dtype=torch.long, device=d)
    out["guard_pullups"] = torch.zeros(B, device=d)
    close_target = env.sc.spec["checkpoints"]["C3"]["min_depth"] + 0.4
    if goals is None:
        g = env.sc.spec["start"]
        goals = torch.tensor([*g["tractor_rear_axle"], g["tractor_yaw"], g["hitch"]]).expand(B, 4)
    goals = goals.to(d)
    done = no_route.clone()  # no route found: counts as a failure (failure code 0, success 0)
    env._snapshot(torch.ones(B, dtype=torch.bool, device=d), torch.zeros_like(env.gear))
    obs = adapter._cat(env._obs())
    limit = int((env.sc.spec["failure"]["time_limit_s"] + 400) / env.dt)
    for _ in range(limit):
        st = env.state
        v = st[:, K.V].abs()
        coast = v * env.params.speed_tau + v * v / (2 * env.params.accel_max)
        steer_r, dir_r, fin_r = tr.step(st, coast)
        speed.dir = dir_r.to(d)
        # handoff: route finished and the truck has stopped -> a fresh attempt from here for the expert
        arrive = routing & fin_r.to(d)
        backing = st[:, K.V] < -0.05
        speed.dir = torch.where(arrive & ~(slot & backing), 0, speed.dir)
        hand = arrive & ((v < 0.05) | (slot & backing))  # a slot plan backing in rolls on into the reverse-in
        if bool(hand.any()):
            err = torch.hypot(st[:, 0] - goals[:, 0], st[:, 1] - goals[:, 1])
            out["handoff_err"] = torch.where(hand, err, out["handoff_err"])
            out["handoff_dyaw"] = torch.where(hand, K.wrap(st[:, K.YAW] - goals[:, 2]), out["handoff_dyaw"])
            out["handoff_hitch"] = torch.where(hand, st[:, K.HITCH], out["handoff_hitch"])
            out["route_time"] = torch.where(hand, route_t, out["route_time"])
            out["route_enc"] = torch.where(hand, env.encroachments.float(), out["route_enc"])
            routing = routing & ~hand
            speed.routing = routing.clone()
            env.time = torch.where(hand, 0., env.time)
            env.next_cp = torch.where(hand, torch.where(slot, 3, 1), env.next_cp)
            speed.closing = speed.closing | (hand & slot)
            for q in ("pullups", "seg_steps", "seg_pullups", "encroachments", "jackknifes", "rescues"):
                setattr(env, q, torch.where(hand, 0, getattr(env, q)))
            env.dir = torch.where(hand, 0, env.dir)
            env.run = torch.where(hand, 0., env.run)
            env.human.inner.reset(hand, True)
            env._snapshot(hand, torch.zeros_like(env.gear))
            obs = adapter._cat(env._obs())
        steer_e = policy(adapter, obs).reshape(B)
        if hasattr(policy, "direction"):  # expert_v4b: its own gear choice while docking (not during a guard pull)
            speed.pol_dir = policy.direction(adapter, obs).long().to(d)
            speed.use_pol = ~routing & ~speed.closing & ~(guard_pulls.bool() & speed.inner.pulling)
        if bool(speed.closing.any()):  # slot plans after the route: closed-loop reverse-in (as planned); a bad
            #                              entry or a stop outside the tolerance aborts (the caller re-plans)
            err = env.sc.trailer_errors(env.state, env.params)
            vv = env.state[:, K.V].abs()
            coast_c = vv * env.params.speed_tau + vv * vv / (2 * env.params.accel_max)
            speed.close_dir = torch.where(err["depth"] + coast_c >= close_target, 0, -1)
            if closure == "track":  # the tracker drove the closure too: stand still at its end
                speed.close_dir = torch.zeros_like(speed.close_dir)
            steer_e = torch.where(speed.closing, closure_steer(env.sc, env.state, env.params), steer_e)
            c3 = env.sc.spec["checkpoints"]["C3"]
            bad = (err["depth"] > -1.5) & (err["depth"] < 1.0) & ((err["rear_u"].abs() > 0.3) | (err["theta"].abs() > 0.12))
            parked_bad = (speed.close_dir == 0) & (vv < 0.05) & ((err["lateral"].abs() > c3["max_lateral"]) |
                                                                (err["theta"].abs() > c3["max_heading"]))
            speed.hold = speed.hold | (speed.closing & ~done & (bad | parked_bad))
        act = torch.where(routing, steer_r.to(d), steer_e)
        s = adapter.step(act.reshape(B, 1))
        info = adapter.last_info
        route_t = torch.where(routing, route_t + env.dt, route_t)
        if env.sc.has_obstacles:
            oc = S.obstacle_clearance(env.sc, env.sc.rects(env.state, env.params))
            live = ~done
            out["min_obst"] = torch.where(live, torch.minimum(out["min_obst"], oc), out["min_obst"])
            hit = live & (oc <= 0)
            out["obst_route"] = torch.where(hit & routing, 1., out["obst_route"])
            out["obst_dock"] = torch.where(hit & ~routing, 1., out["obst_dock"])
            if guard:
                vv = env.state[:, K.V].abs()
                stop = vv * env.params.speed_tau + vv * vv / (2 * env.params.accel_max)
                rate = ((prev_oc - oc) / env.dt).clamp(min=0)
                rate = torch.where(torch.isfinite(rate), rate, torch.zeros_like(rate))
                pred = oc - rate * stop / vv.clamp(min=0.05) - 0.05
                trig = live & (pred < guard_gap) & (vv > 0.02)
                if guard == "recover":  # docking and backing toward it: pull forward (a pull-up), then re-back
                    inner = speed.inner
                    backing = env.state[:, K.V] < -0.02
                    rec = trig & ~routing & ~speed.closing & backing & (guard_pulls < guard_max_pulls)
                    if bool(rec.any()):
                        inner.pulling = inner.pulling | rec
                        inner.by_hitch = inner.by_hitch & ~rec
                        inner.start = torch.where(rec[:, None], env.state[:, :2], inner.start)
                        guard_pulls += rec.long()
                        out["guard_pullups"] = guard_pulls.float()
                    trig = trig & ~rec & ~(inner.pulling & backing)  # a pull-up already commanded: let it start
                speed.hold = speed.hold | trig
            prev_oc = oc
        if bool(speed.hold.any()):  # held (guard or bad slot entry): ends "aborted" once stopped
            stopped = ~done & speed.hold & (env.state[:, K.V].abs() < 0.05)
            out["aborted"] = torch.where(stopped, 1., out["aborted"])
            out["abort_state"] = torch.where(stopped[:, None], env.state, out["abort_state"])
            out["abort_route"] = torch.where(stopped, routing.float(), out.get("abort_route", torch.zeros(B, device=d)))
            done = done | stopped
        if bool(routing.any()):  # no checkpoints, time limit or rescues while routing
            env.next_cp = torch.where(routing, 1, env.next_cp)
            env.hold = torch.where(routing, 0., env.hold)
            env.time = torch.where(routing, 0., env.time)
            for q in ("seg_steps", "seg_pullups", "pullups"):
                setattr(env, q, torch.where(routing, 0, getattr(env, q)))
        term = (s.terminated | s.truncated)
        hard = routing & (info["failure"] > 0)  # left the yard while routing
        fin = ((term & ~routing) | hard) & ~done
        for k, val in (("success", info["success"]), ("failure", info["failure"]), ("time", info["time"]),
                       ("pullups", info["pullups"]), ("rescues", info.get("rescues", info["pullups"] * 0)),
                       ("cp", info["checkpoint"])):
            out[k] = torch.where(fin, val.float(), out[k])
        done |= fin
        obs = s.obs
        if bool(done.all()):
            break
    out["no_route"] = no_route.float()
    out["still_routing"] = (routing & ~done).float()
    out["slot"] = slot.float()
    out.setdefault("abort_route", torch.zeros(B, device=d))
    return out


def report(starts, o, env):
    sc = env.sc
    t = sc.box_frame(starts[:, :2])  # (lateral, depth) of the tractor rear axle relative to the box opening
    dist = t.norm(dim=-1)
    rel = K.wrap(sc.into_yaw + math.pi - starts[:, K.YAW]).abs()  # 0 = tractor already facing away from the box
    ok = o["success"] > 0
    r = {"n": int(ok.numel()), "success": round(float(ok.float().mean()), 4)}
    for i, k in enumerate(FAIL_NAMES, 1):
        r[f"fail_{k}"] = round(float((o["failure"] == i).float().mean()), 4)
    r["reached_C2"] = round(float((o["cp"] >= 2).float().mean()), 4)
    r["by_distance_m"] = {f"{a}-{b}": round(float(ok[(dist >= a) & (dist < b)].float().mean()), 3)
                          for a, b in ((0, 20), (20, 35), (35, 50), (50, 200)) if bool(((dist >= a) & (dist < b)).any())}
    r["by_heading_deg"] = {f"{a}-{b}": round(float(ok[(rel >= math.radians(a)) & (rel < math.radians(b))]
                                                      .float().mean()), 3) for a, b in ((0, 45), (45, 90), (90, 135), (135, 181))}
    if bool(ok.any()):
        r["time_mean_s"] = round(float(o["time"][ok].mean()), 1)
        r["pullups_mean_success"] = round(float(o["pullups"][ok].mean()), 2)
    for k in ("no_route", "still_routing"):
        if k in o:
            r[k] = round(float(o[k].mean()), 4)
    if "obst_route" in o:
        contact = (o["obst_route"] + o["obst_dock"]) > 0
        r["obstacle_contact"] = round(float(contact.float().mean()), 4)
        r["obstacle_contact_route"] = round(float((o["obst_route"] > 0).float().mean()), 4)
        r["obstacle_contact_dock"] = round(float((o["obst_dock"] > 0).float().mean()), 4)
        routed = o["no_route"] == 0
        if bool(routed.any()):
            r["success_given_route"] = round(float(ok[routed].float().mean()), 4)
            r["clean_success_given_route"] = round(float((ok & ~contact)[routed].float().mean()), 4)
        fin = torch.isfinite(o["min_obst"]) & routed
        if bool(fin.any()):
            r["min_obstacle_gap_p05_m"] = round(float(o["min_obst"][fin].quantile(.05)), 3)
    if "route_time" in o:
        h = o["route_time"] > 0
        if bool(h.any()):
            r["handoff_err_mean_m"] = round(float(o["handoff_err"][h].mean()), 2)
            r["handoff_err_p95_m"] = round(float(o["handoff_err"][h].quantile(.95)), 2)
            if "handoff_dyaw" in o:
                r["handoff_yaw_p95_deg"] = round(math.degrees(float(o["handoff_dyaw"][h].abs().quantile(.95))), 1)
                r["handoff_hitch_p95_deg"] = round(math.degrees(float(o["handoff_hitch"][h].abs().quantile(.95))), 1)
            r["route_time_mean_s"] = round(float(o["route_time"][h].mean()), 1)
            r["route_encroach_mean"] = round(float(o["route_enc"][h].mean()), 3)
    return r


def draw_obstacles(ax, obstacles, **kw):
    import matplotlib.patches as mp
    for q in obstacles:
        if q["type"] == "circle":
            ax.add_patch(mp.Circle(q["center"], q["radius"], **kw))
        else:
            r = torch.tensor([[*q["center"], q["yaw"], q["half_length"], q["half_width"]]])
            ax.add_patch(mp.Polygon(S.corners(r)[0].numpy(), closed=True, **kw))


def plot_layouts(starts, o, env, layouts, plans, path, n=12):
    """Grid of example layouts: obstacles, start arrow, route, chosen handoff, outcome."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sc = env.sc
    pick = [b for b in range(len(layouts)) if layouts[b]][:n]
    cols = 4
    rows_ = max(1, math.ceil(len(pick) / cols))
    fig, axs = plt.subplots(rows_, cols, figsize=(4 * cols, 3.4 * rows_), squeeze=False)
    poly = sc.polygon.cpu()
    box = S.box_lines(sc).cpu()
    for ax in axs.flat:
        ax.axis("off")
    for ax, b in zip(axs.flat, pick):
        ax.axis("on")
        ax.fill(poly[:, 0], poly[:, 1], color="#f4f4f4", ec="#999")
        for seg in box:
            ax.plot(seg[:, 0], seg[:, 1], color="#555", lw=1)
        draw_obstacles(ax, layouts[b], fc="#8c564b", ec="k", alpha=.8)
        pl = plans[b]
        if pl is not None and pl.path is not None:
            ax.plot(pl.path[:, 0], pl.path[:, 1], color="#1f77b4", lw=1)
            g = pl.goal
            ax.quiver([g[0]], [g[1]], [-math.sin(g[2])], [-math.cos(g[2])], color="#9467bd", scale=12, width=.01)
        q = starts[b].cpu()
        okb = bool(o["success"][b] > 0)
        hit = bool(o["obst_route"][b] + o["obst_dock"][b] > 0)
        c = "#2ca02c" if okb and not hit else "#d62728"
        ax.quiver([q[0]], [q[1]], [-math.sin(q[2])], [-math.cos(q[2])], color=c, scale=12, width=.012)
        status = "no route" if o["no_route"][b] > 0 else ("ok" if okb else "fail") + (" HIT" if hit else "")
        cand = "" if pl is None else f" h{pl.candidate}"
        ax.set_title(f"#{b} {status}{cand}", fontsize=9)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=6)
    fig.suptitle("dock from anywhere with obstacles (brown); green start = clean success, purple = handoff")
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def plot(starts, o, env, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sc = env.sc
    s, ok = starts.cpu(), (o["success"] > 0).cpu()
    fig, ax = plt.subplots(figsize=(7, 6))
    poly = sc.polygon.cpu()
    ax.fill(poly[:, 0], poly[:, 1], color="#f4f4f4", ec="#999")
    box = sc.spec["box"]
    ax.set_title(f"dock from anywhere: success {float(ok.float().mean()):.0%} (green) / fail (red)")
    for m, c in ((ok, "#2ca02c"), (~ok, "#d62728")):
        q = s[m]
        ax.quiver(q[:, 0], q[:, 1], -torch.sin(q[:, 2]), -torch.cos(q[:, 2]), color=c, alpha=.5, scale=40, width=.003)
    cones = sc.cones.cpu()
    if len(cones):
        ax.plot(cones[:, 0], cones[:, 1], "o", color="#ff7f0e", ms=3)
    ax.set_aspect("equal")
    ax.set_xlabel(f"x (m)   box: {box}")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def evaluate_obstacles(a, show=print):
    """--obstacles: random layouts, same starts for every mode in a.modes (none: no obstacles, route to the spec
    start; default: obstacles, spec start only; sweeps: obstacles with the handoff library). Returns results."""
    import random
    import time

    from lofisim.route import RouteConfig, default_sweeps_path
    from rl.adapter import DockAdapter
    sc0 = S.load_scenario(a.scenario)
    sweeps = None
    if "sweeps" in a.modes:
        if a.sweeps in (None, "box"):  # lofisim.sweeps: box-frame library per slot shape (cached, built on demand)
            from lofisim import sweeps as SW
            sw = SW.for_spec(SW.library(sc0.spec, a.expert, show=show), sc0.spec)
            sweeps = str(__import__("pathlib").Path("data/route") / f"sweeps_eval_{sc0.spec['name']}.pt")
            sw.save(sweeps)
        else:
            sweeps = default_sweeps_path(sc0.spec) if a.sweeps == "legacy" else a.sweeps
            if not __import__("pathlib").Path(sweeps).exists():
                show(f"no sweep library at {sweeps}: building it (legacy builder)")
                build_sweeps(a.scenario, a.expert, sweeps, show=show)
    rng = random.Random(a.seed)

    def adapter():
        return DockAdapter(a.n, device=a.device, seed=a.seed, rigs=True, ranges=scenario_ranges(a.scenario),
                           speed="human", scenario=a.scenario)
    ad = adapter()
    layouts = [sample_layout(ad.env.sc, rng, a.obstacles, a.near_slot) for _ in range(a.n)]
    ad.env.sc.set_batched_obstacles(layouts)
    gen = torch.Generator(ad.device).manual_seed(a.seed)
    starts, valid = sample_starts(ad.env, a.n, gen, a.hitch, a.margin)
    params = ad.env.params
    if a.nodes:  # fixed node budgets (CPU contention does not change the result)
        cfg = RouteConfig(time_cap=None, max_nodes=a.nodes, coarse_nodes=a.nodes // 3, coarse_time=1e9,
                          final_run=a.final_run or 0.0, obstacle_margin=a.obstacle_margin)
    else:
        cfg = RouteConfig(time_cap=a.time_cap, final_run=a.final_run or 0.0, coarse_first=a.coarse_first,
                          obstacle_margin=a.obstacle_margin)
    policy = policy_from(a.expert)
    if a.layout_obs:  # expert_v3: 21 env + 4 rig + 7 lofisim.multi LAYOUT_OBS columns, per-env layouts
        policy = layout_policy(a.expert, a.scenario, layouts)
    res = {"args": {k: (str(v) if not isinstance(v, (int, float, str, list, type(None))) else v)
                    for k, v in vars(a).items()},
           "layouts": {"obstacles_mean": round(sum(map(len, layouts)) / len(layouts), 2),
                       "with_obstacles": round(sum(bool(x) for x in layouts) / len(layouts), 3)}}
    keep = {}
    for mode in a.modes:
        lay = [[] for _ in layouts] if mode == "none" else layouts
        if a.layout_obs:
            policy = layout_policy(a.expert, a.scenario, lay)
        t0 = time.time()
        plans = plan_all(a.scenario, starts, params, a.workers, cfg, lay,
                         sweeps if mode == "sweeps" else None,
                         {"max_tries": a.max_tries, "min_success": a.min_success, "sweep_margin": tuple(float(v) for v in str(a.sweep_margin).split(","))})
        n_online = 0
        if mode == "sweeps" and a.online:
            plans, n_online = online_search(a, plans, starts, params, layouts, sweeps, cfg, show)
        t_plan = time.time() - t0
        ad = adapter()
        ad.env.sc.set_batched_obstacles(layouts)  # contacts are counted against the real layout in every mode
        paths = [pl.path for pl in plans]
        goals = torch.stack([pl.goal if pl.goal is not None else torch.zeros(4) for pl in plans])
        if mode == "none":  # no obstacles at all: the env must not see them either
            ad.env.sc.set_batched_obstacles([[] for _ in layouts])
        guard = a.guard if (mode == "sweeps" or (mode == "default" and a.guard_default)) and a.guard != "none" \
            else False
        o = run_route(ad, policy, starts, paths, goals, [pl.closure_row for pl in plans], guard=guard,
                      guard_gap=a.guard_gap)
        o["phase2"] = torch.zeros(a.n)
        o["infeasible"] = torch.zeros(a.n)
        n_ab = 0
        for phase in range(2, 2 + a.replans):
            ab = torch.nonzero(o["aborted"] > 0).flatten().tolist() if guard else []
            if not ab:
                break
            n_ab += len(ab)
            # stopped near an obstacle or at a bad slot entry: plan into the slot from where it stopped, drive it
            st2 = o["abort_state"][ab].clone()
            st2[:, K.V] = 0
            p2 = K.Params(**{f: getattr(params, f)[ab] for f in params.__dataclass_fields__})
            plans2 = plan_all(a.scenario, st2, p2, a.workers, cfg, [layouts[i] for i in ab], sweeps,
                              {"slot_only": True})
            ad2 = DockAdapter(len(ab), device=a.device, seed=a.seed + phase, rigs=True,
                              ranges=scenario_ranges(a.scenario), speed="human", scenario=a.scenario)
            ad2.env.params = p2
            ad2.layout_rows = torch.tensor(ab)
            ad2.env.sc.set_batched_obstacles([layouts[i] for i in ab])
            o2 = run_route(ad2, policy, st2, [q.path for q in plans2], torch.zeros(len(ab), 4),
                           [q.closure_row for q in plans2], guard=a.guard, guard_gap=a.guard_gap)
            idx = torch.tensor(ab)
            for k in ("success", "failure", "cp"):
                o[k][idx] = o2[k]
            o["time"][idx] = o["time"][idx] + o2["time"]
            for k in ("obst_route", "obst_dock"):
                o[k][idx] = torch.maximum(o[k][idx], o2[k])
            o["min_obst"][idx] = torch.minimum(o["min_obst"][idx], o2["min_obst"])
            o["aborted"][idx] = o2["aborted"]
            o["abort_state"][idx] = o2["abort_state"]
            o["phase2"][idx] = float(phase)
            for j, i in enumerate(ab):
                plans[i].tried = plans[i].tried + [(f"phase{phase}", plans2[j].status, 0.0)]
                if plans2[j].infeasible:
                    o["infeasible"][i] = 1.0
        o["infeasible"] = torch.maximum(o["infeasible"], torch.tensor([1.0 if pl.infeasible else 0.0 for pl in plans]))
        o = {k: v[valid] for k, v in o.items()}
        r = report(starts[valid], o, ad.env)
        vp = [pl for pl, v in zip(plans, valid.tolist()) if v]
        st = {}
        for pl in vp:
            key = pl.status if pl.status != "no_route" else "no_route:" + ",".join(sorted({t[1] for t in pl.tried}))
            key = ("slot:" if pl.kind == "slot" else "") + key
            st[key] = st.get(key, 0) + 1
        r["plan_status"] = st
        r["alt_handoff"] = round(sum(pl.candidate > 0 and pl.kind == "handoff" for pl in vp) / max(len(vp), 1), 4)
        r["slot_plans"] = round(sum(pl.kind == "slot" and pl.path is not None for pl in vp) / max(len(vp), 1), 4)
        inf = o["infeasible"] > 0
        r["infeasible"] = round(float(inf.float().mean()), 4)
        ok_ = o["success"] > 0
        hit_ = (o["obst_route"] + o["obst_dock"]) > 0
        if bool((~inf).any()):
            r["success_given_feasible"] = round(float(ok_[~inf].float().mean()), 4)
            r["clean_success_given_feasible"] = round(float((ok_ & ~hit_)[~inf].float().mean()), 4)
        r["replans"] = n_ab
        r["online_searched"] = n_online
        r["online_found"] = sum(1 for pl in vp if any(t[0] == "online" for t in pl.tried) and pl.path is not None)
        r["still_aborted"] = int((o["aborted"] > 0).sum())
        r["phase2_success"] = int(((o["phase2"] > 0) & ok_).sum())
        r["obstacle_contacts_n"] = int(hit_.sum())
        times = torch.tensor([sum(t[2] for t in pl.tried) for pl in vp]) if vp else torch.zeros(1)
        r["plan_time_mean_s"], r["plan_time_p95_s"] = round(float(times.mean()), 2), round(float(times.quantile(.95)), 2)
        r["plan_wall_s"] = round(t_plan, 1)
        res[mode] = r
        vi = torch.nonzero(valid).flatten().tolist()
        res[mode + "_envs"] = [{"i": i, "kind": vp[j].kind, "status": vp[j].status, "cand": vp[j].candidate,
                                "tried": [list(t) for t in vp[j].tried], "infeasible": vp[j].infeasible,
                                "success": int(o["success"][j]), "failure": int(o["failure"][j]),
                                "contact": int(o["obst_route"][j] + o["obst_dock"][j] > 0),
                                "aborted": int(o["aborted"][j]), "phase": int(o["phase2"][j]),
                                "start": [round(v, 2) for v in starts[i, :4].tolist()], "layout": layouts[i]}
                               for j, i in enumerate(vi)]
        keep[mode] = (o, plans)
        show(f"[{mode}] " + json.dumps({k: r[k] for k in r if not isinstance(r[k], dict)}))
    if a.png:
        mode = a.modes[-1]
        o, plans = keep[mode]
        vi = torch.nonzero(valid).flatten().tolist()
        plot_layouts(starts[valid], o, ad.env, [layouts[i] for i in vi], [plans[i] for i in vi], a.png)
    return res


def main(argv=None):
    from rl.adapter import DockAdapter
    ap = argparse.ArgumentParser()
    ap.add_argument("--expert", default="data/models/deploy/expert.ts")
    ap.add_argument("--scenario", default="scenarios/alley_dock_v1_vnl56.yaml")
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--hitch", type=float, default=0.1, help="start hitch half-width (rad)")
    ap.add_argument("--margin", type=float, default=0.5)
    ap.add_argument("--position", help="lo,hi m of forward positioning before the first reverse (HumanSpeed)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--route", action="store_true", help="route to the handoff pose first (lofisim.route)")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--obstacles", type=int, default=0, help="random layouts of 0..N obstacles per start (routes)")
    ap.add_argument("--near-slot", type=float, default=0.3, help="fraction of obstacles placed near the box mouth")
    ap.add_argument("--modes", default="none,default,sweeps", help="with --obstacles: none, default, sweeps")
    ap.add_argument("--sweeps", help="sweep library: box (default, lofisim.sweeps), legacy (this module's "
                    "per-scenario builder, data/route/sweeps_<name>_<key>.pt) or a .pt path")
    ap.add_argument("--build-sweeps", action="store_true", help="build the handoff sweep library and exit")
    ap.add_argument("--time-cap", type=float, default=20.0, help="s of planning per handoff candidate")
    ap.add_argument("--max-tries", type=int, default=4, help="handoff candidates planned per start")
    ap.add_argument("--coarse-first", action="store_true", help="RouteConfig.coarse_first")
    ap.add_argument("--nodes", type=int, default=400000, help="node budget per search (0: use --time-cap)")
    ap.add_argument("--guard-gap", type=float, default=0.0, help="m: guard stops when the predicted gap falls below")
    ap.add_argument("--replans", type=int, default=3, help="sweeps mode: re-plans into the slot after a stop")
    ap.add_argument("--guard", choices=("recover", "stop", "none"), default="recover",
                    help="sweeps mode: obstacle guard (recover = pull-up, then stop + re-plan after 3)")
    ap.add_argument("--obstacle-margin", type=float, default=0.8, help="m kept from obstacles while routing")
    ap.add_argument("--guard-default", action="store_true", help="also guard the default mode")
    ap.add_argument("--online", action="store_true", help="sweeps mode: per-layout search of set-up poses when no "
                    "library candidate is clear")
    ap.add_argument("--feasibility", help="eval json (--obstacles --json): search the no-clear-handoff layouts")
    ap.add_argument("--layout-obs", action="store_true", help="expert takes lofisim.multi LAYOUT_OBS (expert_v3)")
    ap.add_argument("--min-success", type=float, default=0.85, help="handoff candidates: simulated success needed")
    ap.add_argument("--sweep-margin", default="0.5", help="m between a candidate's sweep and obstacles; comma list "
                    "= tiers tried in order (e.g. 0.5,0.2,0.0)")
    ap.add_argument("--final-run", type=float, default=None, help="m of straight forward run before the handoff "
                    "(RouteConfig.final_run, default 0)")
    ap.add_argument("--png")
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    if a.feasibility:
        res = feasibility(a)
        if a.json:
            with open(a.json, "w") as f:
                json.dump(res, f, indent=1)
        return res
    if a.build_sweeps:
        if a.sweeps == "legacy":  # the original per-scenario builder (rl.expert.anywhere.build_sweeps)
            torch.set_num_threads(max(torch.get_num_threads(), 8))
            _, path = build_sweeps(a.scenario, a.expert)
            return {"sweeps": str(path)}
        from lofisim import sweeps as SW  # the box-frame library, one per slot shape
        spec = S.load_scenario(a.scenario).spec
        SW.library(spec, a.expert, rebuild=True)
        return {"sweeps": str(SW.library_path(spec, a.expert))}
    if a.obstacles > 0:
        a.modes = [m.strip() for m in a.modes.split(",") if m.strip()]
        res = evaluate_obstacles(a)
        print(json.dumps({k: v for k, v in res.items() if k != "args"}, indent=1))
        if a.json:
            with open(a.json, "w") as f:
                json.dump(res, f, indent=1)
        return res
    kw = {"human": {"position": tuple(float(v) for v in a.position.split(","))}} if a.position else {}
    ad = DockAdapter(a.n, device=a.device, seed=a.seed, rigs=True, ranges=scenario_ranges(a.scenario), speed="human",
                     scenario=a.scenario, **kw)
    gen = torch.Generator(ad.device).manual_seed(a.seed)
    starts, valid = sample_starts(ad.env, a.n, gen, a.hitch, a.margin)
    if a.route:
        import time
        t0 = time.time()
        from lofisim.route import RouteConfig
        paths = plan_all(a.scenario, starts, ad.env.params, a.workers,
                         RouteConfig(final_run=a.final_run or 0.0, time_cap=a.time_cap, coarse_first=a.coarse_first))
        print(f"planned {sum(p is not None for p in paths)}/{len(paths)} routes in {time.time() - t0:.0f} s")
        o = run_route(ad, policy_from(a.expert), starts, paths)
    else:
        o = run(ad, policy_from(a.expert), starts)
    o = {k: v[valid] for k, v in o.items()}
    res = {"all": report(starts[valid], o, ad.env), "args": vars(a)}
    print(json.dumps(res, indent=1))
    if a.png:
        plot(starts[valid], o, ad.env, a.png)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)
    return res


if __name__ == "__main__":
    main()
