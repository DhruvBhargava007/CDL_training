"""Batched multi-layout dock env: every env has its own slot layout (box size, cones, yard, obstacles, start).

    pool = LayoutPool([spec, ...], device)           # specs in any frame (lofisim.slots or scenarios/*.yaml)
    env = MultiDockEnv(num_envs, pool, device=..., ranges=..., ...)   # DockEnv kwargs; rules="recover" only
    env.weights = probs over pool layouts (or None for uniform); each fresh attempt draws a layout

All layouts are moved to their canonical box frame (lofisim.slots.canonical_spec: opening at the origin,
into_yaw 0), so the box frame, trailer_errors() and the observation are shared code with DockEnv and every
per-layout quantity is a (B,) or padded (B, N, ...) tensor: box width/depth, C3 min_depth/max_lateral, start pose,
C1 swing direction and size, yard polygon (padded by repeating its last vertex), cones (padded far away), rect obstacles
(padded zero-size far away). With a pool of one layout the first 21 observation columns, rewards and events equal
DockEnv's on that spec bit for bit (tests/test_slots.py).

Observation: DockEnv's 21 columns (OBS, same scaling; "clearance" stays cones only) followed by LAYOUT_OBS:
  slot_width          box width (m) / 4
  slot_depth          box depth (m) / 20
  room_left           free lateral room beside the box opening on the u < 0 side: smallest distance from the box line
                      to an obstacle (or the yard edge) within depth [-3, D] of the box, clamped [0, 6] m, / 6
  room_right          the same on the u > 0 side
  front_room          free distance straight out of the opening (along -into) to the yard edge or an obstacle,
                      clamped [0, 60] m, / 40
  obstacle_clearance  smallest body-to-obstacle surface distance (m), clamped [-1, 5], / 5 (1 = none near)
  yard_clearance      smallest distance from a footprint corner to the yard line (m, 0 outside), clamped [0, 10], / 10
The first three groups are static per layout (computed once in LayoutPool from the spec, see static_features()).
"""
import math

import torch

from . import kinematics as K
from . import scenario as S
from .env import FAIL, OBS, RESCUE, DockEnv, HumanSpeed
from .slots import canonical_spec

LAYOUT_OBS = ("slot_width", "slot_depth", "room_left", "room_right", "front_room", "obstacle_clearance",
              "yard_clearance")
FAR = 1e5


# ---- static per-layout features (pure tensors on CPU, canonical frame) ------------------------------------
def _edge_points(poly, step=0.5):
    a, b = poly, poly.roll(-1, 0)
    out = [poly]
    for i in range(poly.shape[0]):
        n = int(((b[i] - a[i]).norm() / step).ceil())
        if n > 1:
            t = torch.linspace(0, 1, n + 1)[1:-1, None]
            out.append(a[i] + t * (b[i] - a[i]))
    return torch.cat(out)


def _obstacle_points(spec, step=0.25):
    pts = []
    for o in S.obstacles_of(spec):
        if o["type"] == "rect":
            cs = S.corners(torch.tensor([*o["center"], o["yaw"], o["half_length"], o["half_width"]]))
            pts.append(_edge_points(cs, step))
        else:
            a = torch.linspace(0, 2 * math.pi, 24)[:-1]
            pts.append(torch.tensor(o["center"]) + o["radius"] * torch.stack((a.cos(), a.sin()), -1))
    return torch.cat(pts) if pts else torch.zeros(0, 2)


def static_features(cspec):
    """dict of the static layout features (raw metres) of a canonical spec: width, depth, room_left, room_right,
    front_room. Canonical frame: u = x, depth = -z."""
    w, D = cspec["box"]["width"], cspec["box"]["depth"]
    poly = torch.tensor(cspec["yard"]["polygon"], dtype=torch.float32)
    pts = torch.cat([_edge_points(poly), _obstacle_points(cspec)])
    u, d = pts[:, 0], -pts[:, 1]
    near = (d > -3) & (d < D)
    rl = ((-u - w / 2)[near & (u < 0)]).clamp(0, 6)
    rr = ((u - w / 2)[near & (u > 0)]).clamp(0, 6)
    room_l = float(rl.min()) if rl.numel() else 6.0
    room_r = float(rr.min()) if rr.numel() else 6.0
    # front room: march straight out of the opening (u = 0, depth < 0) until outside the yard or hitting something
    obst = _obstacle_points(cspec)
    front = 60.0
    for s in torch.arange(0.0, 60.0, 0.5):
        p = torch.tensor([0.0, float(s)])  # canonical: depth = -z, so out of the box is +z
        if not bool(S.in_polygon(p, poly)) or (obst.numel() and bool(((obst - p).norm(dim=-1) < w / 2).any())):
            front = float(s)
            break
    return {"width": w, "depth": D, "room_left": room_l, "room_right": room_r, "front_room": front}


class LayoutPool:
    """Padded tensors of K canonical layouts. specs: scenario dicts (any frame; same rig/rules sections).
    max_obstacles: keep at most this many obstacles per layout (nearest to the box-to-set-up segment). Rect and
    circle obstacles are padded separately ((K, R, 5) zero-size far rects, (K, C, 3) zero-radius far circles)."""

    def __init__(self, specs, device="cpu", max_obstacles=None):
        if not specs:
            raise ValueError("empty layout pool")
        self.specs = list(specs)
        self.canon = [canonical_spec(s) for s in self.specs]
        self.device = d = torch.device(device)
        c0 = self.canon[0]
        for c in self.canon[1:]:
            if c["rig"] != c0["rig"] or c["failure"] != c0["failure"]:
                raise ValueError("all layouts in a pool must share rig and failure rules")
        K_ = len(self.canon)
        N = max(len(c["yard"]["polygon"]) for c in self.canon)
        M = max(len(c["cones"]["positions"]) for c in self.canon)
        obst = [S.obstacles_of(c) for c in self.canon]
        if max_obstacles is not None:  # keep the ones nearest to the box and the set-up pose
            obst = [sorted(ob, key=lambda o, c=c: _near_key(o, c))[:max_obstacles] for ob, c in zip(obst, self.canon)]
        R = max(sum(o["type"] == "rect" for o in ob) for ob in obst)
        C = max(sum(o["type"] == "circle" for o in ob) for ob in obst)
        poly = torch.zeros(K_, N, 2)
        cones = torch.full((K_, max(M, 1), 2), FAR)
        rects = torch.tensor([FAR, FAR, 0.0, 0.0, 0.0]).repeat(K_, max(R, 0), 1)
        circles = torch.tensor([FAR, FAR, 0.0]).repeat(K_, max(C, 0), 1)
        feats = torch.zeros(K_, 5)
        start = torch.zeros(K_, 4)
        c3 = c0["checkpoints"]["C3"]
        self.min_depth, self.max_lateral, self.min_swing = torch.zeros(K_), torch.zeros(K_), torch.zeros(K_)
        for i, c in enumerate(self.canon):
            p = torch.tensor(c["yard"]["polygon"], dtype=torch.float32)
            poly[i, :len(p)] = p
            poly[i, len(p):] = p[-1]
            if c["cones"]["positions"]:
                q = torch.tensor(c["cones"]["positions"], dtype=torch.float32).reshape(-1, 2)
                cones[i, :len(q)] = q
            r, ci = S.obstacle_tensors(obst[i])
            rects[i, :len(r)] = r
            circles[i, :len(ci)] = ci
            f = static_features(c)
            feats[i] = torch.tensor([f["width"], f["depth"], f["room_left"], f["room_right"], f["front_room"]])
            st = c["start"]
            start[i] = torch.tensor([*st["tractor_rear_axle"], st["tractor_yaw"], st["hitch"]])
            self.min_depth[i] = c["checkpoints"]["C3"]["min_depth"]
            self.max_lateral[i] = c["checkpoints"]["C3"]["max_lateral"]
            self.min_swing[i] = c["checkpoints"]["C1"]["min_yaw_change"]
        self.cone_radius = float(c0["cones"]["radius"])
        self.has_cones = M > 0
        self.n = K_
        self.poly, self.cones, self.rects, self.feats, self.start = (t.to(d) for t in (poly, cones, rects, feats,
                                                                                       start))
        self.circles = circles.to(d)
        self.min_depth, self.max_lateral, self.min_swing = (t.to(d) for t in (self.min_depth, self.max_lateral,
                                                                             self.min_swing))
        # C1 counts only a swing toward the dock: sign of wrap(pi - (start yaw + hitch)), into_yaw = 0
        yaw0 = self.start[:, 2] + self.start[:, 3]
        self.yaw0 = yaw0
        # same rule as DockEnv (math.remainder(target - yaw0, 2 pi) >= 0), evaluated per layout in float64
        self.toward = torch.tensor([1.0 if math.remainder(math.pi - float(y), 2 * math.pi) >= 0 else -1.0
                                    for y in yaw0.cpu().double()], device=d)
        self.template = c0
        self.c3 = c3


def _near_key(o, c):
    """Distance of an obstacle centre to the segment from the box's far end to the set-up pose (canonical)."""
    ax, az = 0.0, -c["box"]["depth"]
    bx, bz = c["start"]["tractor_rear_axle"]
    px, pz = o["center"]
    dx, dz = bx - ax, bz - az
    t = max(0.0, min(1.0, ((px - ax) * dx + (pz - az) * dz) / max(dx * dx + dz * dz, 1e-9)))
    return math.hypot(px - ax - t * dx, pz - az - t * dz)


# ---- batched geometry (per-env polygons, cones, box lines) ---------------------------------------------------
def in_polygon_b(pts, poly):
    """pts (B, P, 2), poly (B, N, 2) -> (B, P) even-odd test."""
    a, b = poly[:, None], poly.roll(-1, 1)[:, None]  # (B, 1, N, 2)
    x, z = pts[..., 0:1], pts[..., 1:2]  # (B, P, 1)
    crosses = (a[..., 1] > z) != (b[..., 1] > z)
    dz = b[..., 1] - a[..., 1]
    xi = a[..., 0] + (z - a[..., 1]) * (b[..., 0] - a[..., 0]) / torch.where(dz == 0, torch.ones_like(dz), dz)
    return ((crosses & (x < xi)).sum(-1) % 2) == 1


def _seg_dist(pts, poly):
    """pts (B, P, 2), poly (B, N, 2) -> (B, P) distance to the polygon boundary."""
    a, b = poly[:, None], poly.roll(-1, 1)[:, None]
    ab = b - a
    q = pts[:, :, None]
    t = (((q - a) * ab).sum(-1) / (ab * ab).sum(-1).clamp(min=1e-12)).clamp(0, 1)
    return (q - (a + t[..., None] * ab)).norm(dim=-1).amin(-1)


def outside_yard_b(rects, poly):
    """rects (B, 2, 5) -> (B,): a corner outside, or a body edge crossing a yard edge (concave yards)."""
    cs = S.corners(rects)  # (B, 2, 4, 2)
    B = cs.shape[0]
    out = ~in_polygon_b(cs.reshape(B, 8, 2), poly).all(-1)
    a, b = cs.reshape(B, 8, 1, 2), cs.roll(-1, -2).reshape(B, 8, 1, 2)
    c, d = poly[:, None], poly.roll(-1, 1)[:, None]

    def cross(o, p, q):
        return (p[..., 0] - o[..., 0]) * (q[..., 1] - o[..., 1]) - (p[..., 1] - o[..., 1]) * (q[..., 0] - o[..., 0])
    hit = (cross(a, b, c) * cross(a, b, d) < 0) & (cross(c, d, a) * cross(c, d, b) < 0)
    return out | hit.any(-1).any(-1)


def hard_stop_b(rects, poly, margin):
    cs = S.corners(rects).reshape(rects.shape[0], 8, 2)
    d = torch.where(in_polygon_b(cs, poly), torch.zeros_like(cs[..., 0]), _seg_dist(cs, poly))
    return (d > margin).any(-1)


def yard_clearance_b(rects, poly):
    cs = S.corners(rects).reshape(rects.shape[0], 8, 2)
    d = torch.where(in_polygon_b(cs, poly), _seg_dist(cs, poly), torch.zeros_like(cs[..., 0]))
    return d.amin(-1)


def box_lines_b(width, depth):
    """(B, 3, 2, 2) painted box segments in the canonical frame (u = x, depth = -z): left, right, back."""
    w, D = width / 2, depth
    z0 = torch.zeros_like(w)
    def p(u, d): return torch.stack((u, -d), -1)
    left = torch.stack((p(-w, z0), p(-w, D)), 1)
    right = torch.stack((p(w, z0), p(w, D)), 1)
    back = torch.stack((p(-w, D), p(w, D)), 1)
    return torch.stack((left, right, back), 1)


def rect_segment_overlap_b(rects, segs):
    """rects (B, N, 5) vs segs (B, S, 2, 2) -> (B, N, S) bool (separating axis; touching counts)."""
    c, yaw, hl, hw = rects[:, :, None, :2], rects[:, :, None, 2], rects[:, :, None, 3], rects[:, :, None, 4]
    a, b = segs[:, None, :, 0], segs[:, None, :, 1]  # (B, 1, S, 2)
    f, lf = K.fwd(yaw), K.left(yaw)
    d = b - a
    n = torch.stack((-d[..., 1], d[..., 0]), -1) / d.norm(dim=-1, keepdim=True).clamp(min=1e-9)
    sep = torch.zeros(c.shape[:-1], dtype=torch.bool, device=c.device).expand(*rects.shape[:2], segs.shape[1])
    for ax, r in ((f, hl), (lf, hw), (n, None)):
        pc = (c * ax).sum(-1)
        rad = r if r is not None else hl * (f * ax).sum(-1).abs() + hw * (lf * ax).sum(-1).abs()
        pa, pb = (a * ax).sum(-1), (b * ax).sum(-1)
        sep = sep | (torch.maximum(pa, pb) < pc - rad) | (torch.minimum(pa, pb) > pc + rad)
    return ~sep


def cone_clearance_b(rects, cones, radius):
    """rects (B, N, 5), cones (B, M, 2) -> (B,) smallest body-surface to cone-surface distance."""
    q = cones[:, None] - rects[..., None, :2]  # (B, N, M, 2)
    f, lf = K.fwd(rects[..., 2])[..., None, :], K.left(rects[..., 2])[..., None, :]
    u = ((q * f).sum(-1).abs() - rects[..., 3:4]).clamp(min=0)
    v = ((q * lf).sum(-1).abs() - rects[..., 4:5]).clamp(min=0)
    return torch.sqrt(u * u + v * v).amin((-1, -2)) - radius


class MultiScenario(S.Scenario):
    """Scenario whose box is canonical (shared) and whose layout-dependent fields are per-env tensors."""


class MultiHuman(HumanSpeed):
    """HumanSpeed with per-env yard polygons and per-env clearance (same rule otherwise)."""

    def __call__(self):
        e = self.env
        st, err = e.state, e.sc.trailer_errors(e.state, e.params)
        hitch = st[:, K.HITCH].abs()
        ahead = st[:, :2] + (e.params.L1 + e.sc.spec["rig"]["tractor"]["front_overhang"] + 2.0)[:, None] * \
            K.fwd(st[:, K.YAW])
        edge = ~in_polygon_b(ahead[:, None], e.poly)[:, 0]
        entry = err["depth"] > -1.5
        el = torch.minimum(torch.full_like(e.width, self.el), e.max_lateral + 0.1)  # narrow slots: line up better
        bad = entry & (err["depth"] < 1.0) & ((err["rear_u"].abs() > el) | (err["theta"].abs() > self.et))
        close = entry & (e.clearance(e.sc.rects(st, e.params)) < self.mc) & (st[:, K.V] < -0.05)
        jack = hitch > self.ph
        start = (bad | close | jack) & ~self.pulling & ~self.positioning & ~edge
        self.start = torch.where(start[:, None], st[:, :2], self.start)
        self.by_hitch = torch.where(start, jack & ~bad & ~close, self.by_hitch)
        self.pulling = self.pulling | start
        gone = (st[:, :2] - self.start).norm(dim=-1)
        self.positioning = self.positioning & (gone < self.pos_dist) & ~edge
        stop = ((gone > self.pd) & (err["depth"] < -4)) | (self.by_hitch & (hitch < 0.15) & (gone > 3)) | edge
        self.pulling = self.pulling & ~stop
        c3 = e.sc.spec["checkpoints"]["C3"]
        v = st[:, K.V].abs()
        coast = v * e.params.speed_tau + v * v / (2 * e.params.accel_max)
        ok = err["lateral"].abs() < c3["max_lateral"]
        park = ok & ((err["depth"] + coast > c3["min_depth"] + 0.6) | (err["depth"] > c3["min_depth"] + 0.1))
        over = err["depth"] > e.sc.box_depth - 0.1
        park, forward = park & ~over, self.pulling | self.positioning | over
        return torch.where(park, 0, torch.where(forward, 1, -1))


class MultiDockEnv(DockEnv):
    """DockEnv with a per-env layout drawn from a LayoutPool at every fresh attempt. rules="recover" only.
    layout_seed seeds the layout draws separately, so the dynamics' random stream equals DockEnv's."""

    def __init__(self, num_envs, pool: LayoutPool, device="cpu", weights_layout=None, layout_seed=12345,
                 human=None, **kw):
        if kw.get("rules", "recover") != "recover":
            raise ValueError("MultiDockEnv supports rules='recover' only")
        if kw.get("reset_to", "start") != "start":
            raise ValueError("MultiDockEnv supports reset_to='start' only")
        self.pool = pool
        self.layout_weights = weights_layout
        self.lgen = torch.Generator(device=torch.device(device)).manual_seed(layout_seed)
        self._human_kw = human or {}
        B, d = num_envs, torch.device(device)
        self.layout = torch.zeros(B, dtype=torch.long, device=d)
        self._gather(torch.ones(B, dtype=torch.bool, device=d), self.layout, init=True)
        super().__init__(num_envs, scenario=pool.template, device=device, human=human, **kw)
        self.human = MultiHuman(self, **self._human_kw)
        self.sc = self._make_sc()
        self.obs_dim = len(OBS) + len(LAYOUT_OBS)
        self.reset()

    # ---- layouts
    def _make_sc(self):
        sc = S.load_scenario(self.pool.template, self.device)  # canonical box: centre 0, into_yaw 0
        sc.__class__ = MultiScenario
        sc.spec = dict(sc.spec)
        sc.spec["checkpoints"] = dict(sc.spec["checkpoints"])
        sc.spec["checkpoints"]["C3"] = dict(sc.spec["checkpoints"]["C3"])
        sc.cones = sc.cones.new_zeros(0, 2)  # cones / obstacles / yard are per env here (see clearance())
        sc.obstacle_rects = self.rects_obst
        sc.obstacle_circles = self.circ_obst
        self._sync_sc(sc)
        return sc

    def _sync_sc(self, sc=None):
        sc = sc or self.sc
        sc.box_width, sc.box_depth = self.width, self.depth
        sc.spec["checkpoints"]["C3"]["min_depth"] = self.min_depth
        sc.spec["checkpoints"]["C3"]["max_lateral"] = self.max_lateral
        sc.obstacle_rects = self.rects_obst
        sc.obstacle_circles = self.circ_obst

    def draw_layouts(self, n):
        w = self.layout_weights
        if w is None:
            return torch.randint(0, self.pool.n, (n,), device=self.layout.device, generator=self.lgen)
        w = torch.as_tensor(w, dtype=torch.float32, device=self.layout.device)
        return torch.multinomial(w / w.sum(), n, replacement=True, generator=self.lgen)

    def _gather(self, m, idx, init=False):
        P = self.pool
        self.layout = torch.where(m, idx, self.layout)
        i = self.layout
        if init:
            self.poly, self.cones_b, self.rects_obst = P.poly[i], P.cones[i], P.rects[i]
            self.circ_obst = P.circles[i]
            self.feats, self.start_b = P.feats[i], P.start[i]
            self.width, self.depth = P.feats[i, 0].clone(), P.feats[i, 1].clone()
            self.min_depth, self.max_lateral = P.min_depth[i], P.max_lateral[i]
            self.yaw0, self.toward, self.min_swing = P.yaw0[i], P.toward[i], P.min_swing[i]
            return

        def w(old, new):
            return torch.where(m.reshape(-1, *([1] * (old.dim() - 1))), new, old)
        self.poly, self.cones_b, self.rects_obst = w(self.poly, P.poly[i]), w(self.cones_b, P.cones[i]), \
            w(self.rects_obst, P.rects[i])
        self.circ_obst = w(self.circ_obst, P.circles[i])
        self.feats, self.start_b = w(self.feats, P.feats[i]), w(self.start_b, P.start[i])
        self.width, self.depth = self.feats[:, 0].clone(), self.feats[:, 1].clone()
        self.min_depth, self.max_lateral = w(self.min_depth, P.min_depth[i]), w(self.max_lateral, P.max_lateral[i])
        self.yaw0, self.toward = w(self.yaw0, P.yaw0[i]), w(self.toward, P.toward[i])
        self.min_swing = w(self.min_swing, P.min_swing[i])
        self._sync_sc()

    def set_layouts(self, idx):
        """Fix the layout of every env (B,) long (None: draw again); takes effect at the next fresh reset."""
        self._forced = None if idx is None else torch.as_tensor(idx, device=self.device, dtype=torch.long)

    # ---- geometry per env
    def clearance(self, rects):
        c = cone_clearance_b(rects, self.cones_b, self.pool.cone_radius) if self.pool.has_cones else \
            rects.new_full(rects.shape[:1], torch.inf)
        if self.rects_obst.shape[1] or self.circ_obst.shape[1]:
            c = torch.minimum(c, self.obstacle_clearance(rects))
        return c

    def obstacle_clearance(self, rects):
        """Cached per (state, obstacle) tensor objects: called by HumanSpeed, the step and the observation on the
        same state, and the rect-rect test is the most expensive part of a step."""
        if not (self.rects_obst.shape[1] or self.circ_obst.shape[1]):
            return rects.new_full(rects.shape[:1], torch.inf)
        key = getattr(self, "_occ", None)
        if key is not None and key[0] is self.state and key[1] is self.rects_obst and key[2] is self.params.L1 \
                and key[3].shape[0] == rects.shape[0]:
            return key[3]
        v = S.obstacle_clearance(self.sc, rects)
        self._occ = (self.state, self.rects_obst, self.params.L1, v)
        return v

    def encroachment(self, rects):
        return outside_yard_b(rects, self.poly) | (self.clearance(rects) < 0) | \
            rect_segment_overlap_b(rects, box_lines_b(self.width, self.depth)).any(-1).any(-1)

    # ---- reset
    def _fresh(self, m):
        if hasattr(self, "sc") and isinstance(self.sc, MultiScenario):
            forced = getattr(self, "_forced", None)
            idx = forced if forced is not None else self.draw_layouts(self.B)
            self._gather(m, idx)
        new = self.ranges.sample(self.B, self.device, self.gen)
        self.params.set_where(m, new)
        base = torch.cat([self.start_b, self.start_b.new_zeros(self.B, 2)], 1)
        nz = torch.tensor([self.start_noise[0]] * 2 + list(self.start_noise[1:]) + [0., 0.], device=self.device)
        s = base + nz * (2 * torch.rand(self.B, 6, device=self.device, generator=self.gen) - 1)
        self.state = torch.where(m[:, None], s, self.state)
        self.time = torch.where(m, 0., self.time)
        self.gear = torch.where(m, -1, self.gear)
        self.pullups = torch.where(m, 0, self.pullups)
        self.next_cp = torch.where(m, 1, self.next_cp)
        self.min_clearance = torch.where(m, torch.inf, self.min_clearance)
        self.rescues, self.encroachments, self.jackknifes = (torch.where(m, 0, q) for q in
                                                             (self.rescues, self.encroachments, self.jackknifes))
        self._clear(m, True)
        self._snapshot(m, torch.zeros_like(self.gear))

    def reset(self, mask=None, checkpoint=None):
        if not isinstance(getattr(self, "sc", None), MultiScenario):
            return None  # DockEnv.__init__'s reset, before the per-env scenario exists
        return super().reset(mask, checkpoint)

    def _potential(self, err, min_depth=None):
        md = self.min_depth if min_depth is None else min_depth
        far = err["axle_u"].abs()
        depth_to_go = (md - err["depth"]).clamp(min=0)
        aligned = torch.exp(-(far / 2) ** 2)
        return -(far + 3 * err["theta"].abs() + depth_to_go * (0.3 + 0.7 * aligned) + 5 * (1 - aligned))

    # ---- step (DockEnv.step, rules="recover", with per-env geometry)
    def step(self, action):
        action = torch.as_tensor(action, device=self.device, dtype=self.state.dtype)
        if action.dim() == 1:
            action = action[:, None]
        if action.shape != (self.B, self.act_dim):
            raise ValueError(f"expected action ({self.B}, {self.act_dim}), got {tuple(action.shape)}")
        steer = action[:, 0].clamp(-1, 1)
        want = self.human() if self.speed_mode == "human" else \
            (action[:, 1] > 1 / 3).long() - (action[:, 1] < -1 / 3).long()
        self.want = want
        p, sc, spec = self.params, self.sc, self.sc.spec
        phi0 = self._potential(sc.trailer_errors(self.state, p))
        fail = torch.zeros(self.B, dtype=torch.long, device=self.device)
        h = self.dt / self.substeps
        for _ in range(self.substeps):
            changing = (want != 0) & (want != self.gear)
            still = self.state[:, K.V].abs() < 0.05
            self.shift = torch.where(changing & still, self.shift + h, torch.zeros_like(self.shift))
            done_shift = changing & (self.shift >= p.shift_delay)
            self.gear = torch.where(done_shift, want, self.gear)
            go = (want != 0) & (want == self.gear)
            vt = torch.where(go, torch.where(self.gear > 0, p.creep_fwd, -p.creep_rev), 0.)
            self.state = K.advance(self.state, vt, steer, p, h)
        pulled = self._pullup(self.dt)
        self.time = self.time + self.dt
        self.seg_steps = self.seg_steps + 1
        ru = self.rule
        rects = sc.rects(self.state, p)
        self.min_clearance = torch.minimum(self.min_clearance, self.clearance(rects))  # end of step (DockEnv: substeps)
        enc = self.encroachment(rects)
        new_enc, self.contact = enc & ~self.contact, enc
        jk = self.state[:, K.HITCH].abs() > ru["jackknife_warn"]
        new_jk, self.jack_on = jk & ~self.jack_on, jk
        self.encroachments = self.encroachments + new_enc.long()
        self.jackknifes = self.jackknifes + new_jk.long()
        fail = torch.where(hard_stop_b(rects, self.poly, ru["yard_margin"]), FAIL["hard_stop"], fail)

        err = sc.trailer_errors(self.state, p)
        cps, ok = spec["checkpoints"], fail == 0
        swing = K.wrap(K.trailer_yaw(self.state) - self.yaw0) * self.toward
        c1 = swing >= self.min_swing
        c2 = (err["depth"] >= cps["C2"]["min_depth"]) & (err["rear_u"].abs() < self.width / 2)
        c = cps["C3"]
        in_tol = (err["depth"] >= self.min_depth) & (err["depth"] <= self.depth) & \
            (err["lateral"].abs() <= self.max_lateral) & (err["theta"].abs() <= c["max_heading"])
        stopped = self.state[:, K.V].abs() <= c["max_speed"]
        self.hold = torch.where((self.next_cp == 3) & in_tol & stopped, self.hold + self.dt, 0.)
        hit = ok & torch.where(self.next_cp == 1, c1, torch.where(self.next_cp == 2, c2,
                                                                 self.hold >= c["hold_s"] - 1e-4))
        success = hit & (self.next_cp == 3)
        self._snapshot(hit, self.next_cp.clamp(max=3))
        self.next_cp = self.next_cp + hit.long()
        self.seg_steps = torch.where(hit, 0, self.seg_steps)
        self.seg_pullups = torch.where(hit, 0, self.seg_pullups)

        truncated = ok & ~success & (self.time >= spec["failure"]["time_limit_s"] - 1e-4)
        fail = torch.where(truncated, FAIL["timeout"], fail)
        terminated = success | ~ok
        why = torch.zeros_like(fail)
        n_seg = math.ceil((ru["max_segment_s"] - 1e-4) / self.dt - 1e-9)
        why = torch.where(self.seg_steps >= n_seg, RESCUE["segment_time"], why)
        why = torch.where(self.seg_pullups >= ru["max_pullups_per_segment"], RESCUE["pullups"], why)
        why = torch.where(self.state[:, K.HITCH].abs() > ru["hard_hitch"], RESCUE["hard_hitch"], why)
        why = torch.where(terminated | truncated, 0, why)
        rescued = why > 0
        terms = {
            "progress": self._potential(err) - phi0,
            "checkpoint": (hit & ~success).float(),
            "success": success.float(),
            "failure": (~ok).float(),
            "time": torch.full_like(self.time, self.dt),
            "pullup": pulled,
            "smooth": (steer - self.last_action) ** 2,
            "encroach": new_enc.float(), "contact": enc.float() * self.dt, "jackknife": new_jk.float(),
            "rescue": rescued.float(),
        }
        terms = {k: self.w[k] * t for k, t in terms.items()}
        reward = sum(terms.values())
        self.last_action = steer
        obs = self._obs(err)
        pts = self.penalty_points()
        final = ru["final_lateral_per_m"] * err["lateral"].abs() + ru["final_heading_per_rad"] * err["theta"].abs()
        info = {"reward_terms": terms, "success": success, "failure": fail, "checkpoint": self.next_cp - 1,
                "checkpoint_hit": hit, "pullups": self.pullups.clone(), "time": self.time.clone(),
                "final_lateral": err["lateral"], "final_heading": err["theta"], "depth": err["depth"],
                "clearance": self.min_clearance.clone(), "mode": want, "final_obs": obs,
                "final_state": self.state.clone(), "layout": self.layout.clone(),
                "min_depth": self.min_depth.clone(),
                "encroachments": self.encroachments.clone(), "jackknifes": self.jackknifes.clone(),
                "rescued": rescued, "rescue_reason": why, "seg_pullups": self.seg_pullups.clone(),
                "encroaching": enc, "penalty_points": pts, "score": pts + final}
        if bool(rescued.any()):
            self._restore(rescued, (self.next_cp - 1).clamp(0, 2))
            self.rescues = self.rescues + rescued.long()
            obs = self._obs()
        info["rescues"] = self.rescues.clone()
        done = terminated | truncated
        if self.auto_reset and bool(done.any()):
            self._fresh(done)
            obs = self._obs()
        return obs, reward, terminated, truncated, info

    def _obs(self, err=None):
        s, p, sc = self.state, self.params, self.sc
        err = sc.trailer_errors(s, p) if err is None else err
        rects = sc.rects(s, p)
        t = sc.box_frame(s[:, :2])
        a = K.wrap(sc.into_yaw + torch.pi - s[:, K.YAW])
        clr = cone_clearance_b(rects, self.cones_b, self.pool.cone_radius) if self.pool.has_cones else \
            rects.new_full(rects.shape[:1], torch.inf)
        f = self.feats
        cols = [t[:, 0] / 20, t[:, 1] / 20, a.sin(), a.cos(), err["axle_u"] / 20, err["axle_depth"] / 20,
                err["theta"].sin(), err["theta"].cos(), s[:, K.HITCH].sin(), s[:, K.HITCH].cos(), s[:, K.V] / 2,
                s[:, K.STEER] / p.max_steer, self.gear.float(), err["rear_u"] / 2, err["depth"] / 20,
                clr.clamp(-1, 5) / 5, (self.next_cp == 1).float(), (self.next_cp == 2).float(),
                (self.next_cp >= 3).float(), self.time / sc.spec["failure"]["time_limit_s"],
                self.want.float(),
                f[:, 0] / 4, f[:, 1] / 20, f[:, 2] / 6, f[:, 3] / 6, f[:, 4].clamp(0, 60) / 40,
                self.obstacle_clearance(rects).clamp(-1, 5) / 5, yard_clearance_b(rects, self.poly).clamp(0, 10) / 10]
        return torch.stack(cols, -1)


class LayoutObs:
    """The 7 LAYOUT_OBS columns for one spec in its own (world/scenario) frame, for deployment and for DockEnv-based
    code: obs = torch.cat([dockenv_obs(21), rig_obs(4), LayoutObs(spec)(state, params)], -1) is the expert_v3
    input. Static columns come from static_features(canonical_spec(spec)); obstacle and yard clearance from the
    rig footprint (spec obstacles; the yard polygon). Optional spec key `layout_yard: {polygon: [...]}` (scenario
    frame): the yard used for these features instead of spec['yard'] (which stays the routing / scoring yard)."""

    def __init__(self, spec, device="cpu"):
        self.sc = S.load_scenario(spec, device)
        if spec.get("layout_yard"):  # optional: the yard the expert should SEE (e.g. the depot lot) when the spec's
            # yard is a bigger drivable region (roads + lot) used for routing and scoring
            spec = {**spec, "yard": {"polygon": spec["layout_yard"]["polygon"]}}
        self.yard = torch.tensor(spec["yard"]["polygon"], dtype=torch.float32, device=device)
        f = static_features(canonical_spec(spec))
        self.static = torch.tensor([f["width"] / 4, f["depth"] / 20, f["room_left"] / 6, f["room_right"] / 6,
                                    min(f["front_room"], 60.0) / 40], device=device)

    def __call__(self, state, params):
        rects = self.sc.rects(state, params)
        B = state.shape[0]
        oc = S.obstacle_clearance(self.sc, rects) if self.sc.has_obstacles else rects.new_full((B,), torch.inf)
        yc = yard_clearance_b(rects, self.yard[None].expand(B, -1, -1))
        return torch.cat([self.static.expand(B, 5), (oc.clamp(-1, 5) / 5)[:, None], (yc.clamp(0, 10) / 10)[:, None]],
                         -1)

    def as_dict(self, state, params):
        return dict(zip(LAYOUT_OBS, self(state, params)[0].tolist()))


MIN_PULLUP_ROOM = None  # m of forward room beyond the box mouth to require (deploy.auto --min-pullup-room); None:
#                         not checked. 4 m refused Council Bluffs slot 7 (-0.1 m), but that slot docks in the
#                         ATS-calibrated fake game (2/2, 2026-12-01), so the rule is off by default


def pullup_room(spec):
    """m of free yard straight out of the box mouth beyond a straight rig whose trailer rear is at the opening
    (front_room of static_features minus the rig length L1 + front overhang + L2 + rear overhang). Recover-first
    docking needs pull-ups at the mouth; with less than MIN_PULLUP_ROOM a misaligned entry cannot be corrected
    (Council Bluffs warehouse slot 7: about 1 m, every misaligned attempt timed out)."""
    t, r = spec["rig"]["tractor"], spec["rig"]["trailer"]
    length = t["L1"] + t["front_overhang"] + r["L2"] + r["rear_overhang"]
    return static_features(canonical_spec(spec))["front_room"] - length
