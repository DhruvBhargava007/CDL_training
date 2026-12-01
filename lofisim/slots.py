"""Slot-layout generator: random dock-slot geometries as scenario specs (the scenarios/*.yaml schema).

    from lofisim.slots import sample_spec, setup_pose, scenario_from_spec, canonical_spec
    spec = sample_spec(random.Random(0))             # dict, same schema as scenarios/alley_dock_v1_vnl56.yaml
    sc = scenario_from_spec(spec)                    # lofisim Scenario (load_scenario accepts a dict)
    pose = setup_pose(spec)                          # (x, z, tractor yaw, hitch): handoff pose for this layout,
                                                     # e.g. lofisim.route.Planner(sc, params, goal=pose)
    python -m lofisim.slots --n 12 --png layouts.png     # draw some layouts

Layout distribution (LayoutDist; all ASSUMPTIONS, chosen to cover the brief and the two map-derived slots, not
measured):
  slot width 3.3-5.0 m, depth 15-20 m (10%: a large marker 5-7.6 x 20-30 m, like the academy parking slot of
  alley_dock_v1_vnl56_map_factory_frenzy.yaml); slot angle alpha (between the approach lane and the slot axis)
  90 deg or 45-75 deg, leaning so that a rig that has driven past the slot backs in with a trailer swing of alpha
  (the usual angled-dock layout; the opposite lean is a drive-in layout and is not generated); slot on the driver
  side (rig drives past with the slot on its left, as the trained layout) or the blind side (mirror image);
  neighbouring slots on either side empty or occupied by a parked 53 ft or 28 ft trailer (rect obstacles); 15%: a
  row of bollards along the free slot sides 1.5-4 m outside the lines (academy parking); cones on the box lines
  (as the trained layout), at the opening only, or none; the yard is a rectangle around the lane, box, neighbours
  and set-up pose with random margins (front room = distance from the lane centre line to the far yard edge,
  14-24 m; 15%: tight 5-12 m, like alley_dock_v1_vnl56_map_council_bluffs_whs.yaml), optionally with a notch cut
  out of a corner (L-shape) or a slanted front edge, and a random placement in the world (the scenario frame is
  arbitrary: lofisim's observation is in the box frame). Training randomizes the set-up pose too (R 14-25 m,
  lead-in -0.2-6 m; the Council Bluffs start, 0.8x the trained one, is R ~14.8, lead-in ~2).

Set-up pose (setup_pose): the rig straight (hitch 0), on the lane, where a trailer-axle arc of radius R (default
21.2 m) starting along the lane and turning by alpha ends on the slot centre line, tangent to it, `lead_in` m
before the opening (default_lead_in: -0.2 m at 90 deg, 5 m at <= 75 deg; default_R: 23 m instead of 21.2 for an
angled slot in a tight yard). fit_setup_pose() falls back to smaller
arcs when the yard or obstacles block the default. With R = 21.2, lead_in = -0.2 this is exactly the trained start (32, 21) of
alley_dock_v1_vnl56.yaml for the 90 deg driver-side box.

C1 (trailer swing) needs alpha / 2 (trained: 45 deg of 90). C3 tolerance scales with the slot: max_lateral = clip(free - 0.1, 0.1, 0.25), free = width / 2 - trailer half
width - cone radius (if cones sit on the lines); min_depth = depth - 1.5 (trained: 18 -> 16.5).

Canonical frame (canonical_spec): every geometry moved into the box frame (opening at the origin, into_yaw 0).
The multi-layout env (lofisim.multi) simulates in it; observations are identical to the world-frame spec's.
"""
import argparse
import copy
import math
import random
from dataclasses import dataclass
from pathlib import Path

import yaml

from . import scenario as S

BASE = Path(__file__).resolve().parents[1] / "scenarios/alley_dock_v1_vnl56.yaml"
FAMILY_KEYS = ("angle", "side", "width", "neighbours")
TRAILER_BODY = {"53": 16.15, "28": 8.53}  # m, parked neighbour trailer body length


def base_spec(path=BASE):
    return yaml.safe_load(Path(path).read_text())


# ---- small 2D helpers (pure Python; scenario frame: x east, z south, fwd(yaw) = (-sin yaw, -cos yaw)) -------
def fwd(yaw):
    return (-math.sin(yaw), -math.cos(yaw))


def yaw_of(v):
    return math.atan2(-v[0], -v[1])


def wrap(a):
    return math.pi - (math.pi - a) % (2 * math.pi)


class BoxFrame:
    """(u, depth) box frame of a spec's box <-> scenario frame. u: right of the into direction."""

    def __init__(self, box):
        self.o = [float(v) for v in box["opening_center"]]
        self.yaw = float(box["into_yaw"])
        self.into = fwd(self.yaw)
        self.right = (-self.into[1], self.into[0])  # = -left(yaw) = (cos yaw, -sin yaw)

    def to_world(self, u, d):
        return [self.o[0] + u * self.right[0] + d * self.into[0], self.o[1] + u * self.right[1] + d * self.into[1]]

    def vec_to_world(self, vu, vd):
        return (vu * self.right[0] + vd * self.into[0], vu * self.right[1] + vd * self.into[1])

    def from_world(self, p):
        dx, dz = p[0] - self.o[0], p[1] - self.o[1]
        return dx * self.right[0] + dz * self.right[1], dx * self.into[0] + dz * self.into[1]


def side_of(spec):
    """+1 if the rig starts on the +u side of the box (driver side when it faces away from the box), else -1."""
    bf = BoxFrame(spec["box"])
    u, _ = bf.from_world(spec["start"]["tractor_rear_axle"])
    return 1 if u >= 0 else -1


def default_lead_in(alpha):
    """Lead-in (m) of the default set-up pose: -0.2 for a 90 deg slot (the trained start), 5.0 for slots at 75 deg
    or less, linear in between. From the expert_v3 set-up sweeps (rl.expert.eval_slots.sweep_setup, 112 layouts
    per cell, data/runs/expert_v3/sweep_setup_v3_b.txt): at R 21.2 angled slots dock 0.87/0.89/0.93 with lead-in
    -0.2 and 0.96/0.98/1.00 with 5 m (45-55/55-65/65-75 deg); 90 deg slots are flat (0.98-1.00)."""
    deg = math.degrees(alpha)
    return -0.2 + 5.2 * min(1.0, max(0.0, (90.0 - deg) / 15.0))


TIGHT_ROOM = 13.0  # m from the lane to the far yard edge below which a yard counts as tight


def default_R(alpha, tight):
    """Arc radius of the default set-up pose: 21.2 m, or 23 m for an angled slot in a tight yard (angled + tight
    docks 0.88 at 21.2 / 5 and 0.93 at 23 / 5 in the same sweep; 90 deg tight yards are 0.99-1.00 either way)."""
    return 23.0 if tight and math.degrees(alpha) < 89.9 else 21.2


def far_room(spec, pose, step=0.5, limit=40.0):
    """m from the tractor rear axle at `pose` to the yard edge, straight across the lane away from the box."""
    import torch
    if not spec.get("yard"):
        return limit
    poly = torch.tensor(spec["yard"]["polygon"], dtype=torch.float32)
    x, z, yaw = pose[0], pose[1], pose[2]
    f = fwd(yaw)
    n = (-f[1], f[0])
    o = spec["box"]["opening_center"]
    if (o[0] - x) * n[0] + (o[1] - z) * n[1] > 0:  # n must point away from the box
        n = (-n[0], -n[1])
    s = 0.0
    while s < limit:
        if not bool(S.in_polygon(torch.tensor([x + s * n[0], z + s * n[1]]), poly)):
            return s
        s += step
    return limit


SETUP_FALLBACKS = ((None, None), (21.2, 2.0), (19.0, 2.0), (17.0, 2.0), (19.0, -0.2), (17.0, 4.0), (17.0, -0.2),
                   (14.8, 4.0), (14.8, 2.0))


def fit_setup_pose(spec, margin=0.5, candidates=SETUP_FALLBACKS, **kw):
    """setup_pose() for a spec whose yard / obstacles may not leave room for the default: the first (R, lead_in)
    of `candidates` (None = default_R / default_lead_in) whose rig footprint, grown by `margin` m, is inside the yard and clear
    of the box lines, cones and obstacles. Order = the expert_v3 sweeps' preference (Council Bluffs warehouse: the
    default is blocked by the yard edge 5 m past the lane; (17, 2) is the first clear one and docks 0.83 vs 0.19
    from the map's own 0.8x start). Returns (pose, (R, lead_in)); raises ValueError if none is clear."""
    import torch

    from . import kinematics as K
    sc = S.load_scenario(spec)
    p = K.ParamRanges.nominal(spec["rig"]).sample(1, "cpu")
    for R, L in candidates:
        pose = setup_pose(spec, R=R, lead_in=L, **kw)
        st = torch.tensor([[*pose, 0.0, 0.0]], dtype=torch.float32)
        r = sc.rects(st, p).clone()
        r[..., 3:5] += margin
        if not bool(S.encroachment(sc, r)[0]):
            return pose, (R, L)
    raise ValueError("no clear set-up pose among the candidates")


def setup_pose(spec, side=None, alpha=None, R=None, lead_in=None, rig=None, tight=None):
    """Handoff (set-up) pose (x, z, tractor_yaw, hitch) for the spec's box: the rig straight on the lane, where a
    trailer-axle arc of radius R turning by alpha (slot angle, rad; default from spec['layout'] or pi/2) ends on
    the slot centre line `lead_in` m before the opening. side +1: rig on the +u side, facing away (the slot on
    the driver's side); -1: mirror (blind side). Default from spec['layout']['side'], else from spec['start']."""
    lay = spec.get("layout") or {}
    if alpha is None:
        alpha = math.radians(lay.get("angle_deg", 90.0))
    if side is None:
        side = {"driver": 1, "blind": -1}.get(lay.get("side"), None)
        side = side if side is not None else side_of(spec)
    if lead_in is None:
        lead_in = default_lead_in(alpha)
    if R is None:  # default_R: needs to know whether the yard is tight (spec layout, else measured)
        if tight is None:
            if "front_room" in lay:
                tight = lay["front_room"] < TIGHT_ROOM
            elif math.degrees(alpha) < 89.9:
                p0 = setup_pose(spec, side, alpha, 21.2, lead_in, rig, tight=False)
                tight = far_room(spec, p0) < TIGHT_ROOM
            else:
                tight = False
        R = default_R(alpha, tight)
    rig = rig or spec["rig"]
    L2, h = rig["trailer"]["L2"], rig["tractor"]["hitch_offset"]
    tu, td = side * R * (1 - math.cos(alpha)), -lead_in - R * math.sin(alpha)  # trailer axle at the arc start
    fu, fd = side * math.sin(alpha), -math.cos(alpha)  # tractor heading (= -reversing direction)
    bf = BoxFrame(spec["box"])
    x, z = bf.to_world(tu + (L2 - h) * fu, td + (L2 - h) * fd)
    return (x, z, wrap(yaw_of(bf.vec_to_world(fu, fd))), 0.0)


def c3_tolerance(width, cones_on_lines, trailer_width=2.6, cone_radius=0.2):
    free = width / 2 - trailer_width / 2 - (cone_radius if cones_on_lines else 0.0)
    return min(0.25, max(0.1, free - 0.1))


@dataclass
class LayoutDist:
    """Sampling ranges. p_*: probabilities. Widths/depths uniform; angle: 90 with p_square else U(angle)."""
    width: tuple = (3.3, 5.0)
    depth: tuple = (15.0, 20.0)
    p_square: float = 0.5
    angle: tuple = (45.0, 75.0)
    p_blind: float = 0.5
    p_neighbour: float = 0.5           # per side: neighbouring slot occupied
    p_neighbour_28: float = 0.25       # an occupied neighbour is a 28 ft trailer (else 53 ft)
    neighbour_gap: tuple = (0.2, 1.5)  # m from the back line to the parked trailer's rear
    neighbour_lat: float = 0.3         # m, max lateral jitter (also capped by the slot's free room)
    neighbour_yaw: float = 0.035       # rad
    cones: tuple = (0.5, 0.25, 0.25)   # P(on lines as trained), P(opening only), P(none)
    front_room: tuple = (14.0, 24.0)   # m from the lane centre line (the set-up line) to the far yard edge
    p_tight: float = 0.15              # yard edge close beyond the lane (map: Council Bluffs warehouse, ~5 m)
    tight_room: tuple = (5.0, 12.0)
    p_large: float = 0.1               # large marker (map: academy parking, 7.5 x 29 m)
    large_width: tuple = (5.0, 7.6)
    large_depth: tuple = (20.0, 30.0)
    p_bollards: float = 0.15           # a row of bollards / poles along both sides of the slot (academy parking)
    bollard_offset: tuple = (1.5, 4.0)  # m outside the box lines
    bollard_spacing: tuple = (3.0, 5.0)
    back_margin: tuple = (1.0, 4.0)    # m behind the deepest box / neighbour corner
    ahead_margin: tuple = (6.0, 20.0)  # m past the tractor front at the set-up pose
    behind_margin: tuple = (8.0, 25.0)  # m beyond the far end of the box / neighbours along the lane
    p_notch: float = 0.25
    p_slant: float = 0.2
    slant: float = 0.15                # rad, max slant of the far (front) yard edge
    R: tuple = None                    # set-up arc radius range (m); None: default_R (21.2, or 23 angled + tight)
    lead_in: tuple = None              # None: default_lead_in(alpha)
    world: bool = True                 # random placement / rotation of the whole layout


def _u(rng, r):
    return r[0] if r[0] == r[1] else rng.uniform(*r)


def sample_params(rng: random.Random, dist: LayoutDist | None = None):
    dist = dist or LayoutDist()
    angle = 90.0 if rng.random() < dist.p_square else rng.uniform(*dist.angle)
    cones = rng.choices(("lines", "opening", "none"), weights=dist.cones)[0]
    nb = {}
    for s in ("left", "right"):  # left: u < 0 neighbour, right: u > 0
        if rng.random() < dist.p_neighbour:
            nb[s] = {"trailer": "28" if rng.random() < dist.p_neighbour_28 else "53",
                     "gap": rng.uniform(*dist.neighbour_gap), "lat": rng.uniform(-1, 1),
                     "yaw": rng.uniform(-1, 1) * dist.neighbour_yaw}
    large = rng.random() < dist.p_large
    width = rng.uniform(*(dist.large_width if large else dist.width))
    depth = rng.uniform(*(dist.large_depth if large else dist.depth))
    room = rng.uniform(*(dist.tight_room if rng.random() < dist.p_tight else dist.front_room))
    bollards = [rng.uniform(*dist.bollard_offset), rng.uniform(*dist.bollard_spacing)] \
        if rng.random() < dist.p_bollards else None
    return {"width": width, "depth": depth, "angle_deg": angle, "bollards": bollards,
            "side": "blind" if rng.random() < dist.p_blind else "driver", "cones": cones, "neighbours": nb,
            "front_room": room, "back_margin": rng.uniform(*dist.back_margin),
            "ahead_margin": rng.uniform(*dist.ahead_margin), "behind_margin": rng.uniform(*dist.behind_margin),
            "notch": rng.random() < dist.p_notch, "slant": rng.uniform(-dist.slant, dist.slant)
            if rng.random() < dist.p_slant else 0.0, "R": None if dist.R is None else _u(rng, dist.R),
            "lead_in": None if dist.lead_in is None else _u(rng, dist.lead_in),
            "world": [rng.uniform(-200, 200), rng.uniform(-200, 200), rng.uniform(-math.pi, math.pi)]
            if dist.world else [0.0, 0.0, 0.0], "notch_seed": rng.random()}


def build_spec(lp: dict, base: dict | None = None, name="slot"):
    """Scenario spec (dict) from layout parameters (sample_params). The box is built in its own frame and the whole
    layout is then placed with lp['world'] = (x, z, yaw of the into direction)."""
    base = copy.deepcopy(base or base_spec())
    w, D, alpha = lp["width"], lp["depth"], math.radians(lp["angle_deg"])
    side = 1 if lp["side"] == "driver" else -1
    wx, wz, wyaw = lp["world"]
    box = {"opening_center": [wx, wz], "into_yaw": wyaw, "width": w, "depth": D}
    bf = BoxFrame(box)
    rig = base["rig"]
    # cones (box frame), centred on the lines like the trained layout
    cr = base["cones"]["radius"]
    if lp["cones"] == "lines":
        ds = [0.0, D / 3, 2 * D / 3, D]
    elif lp["cones"] == "opening":
        ds = [0.0]
    else:
        ds = []
    cones_bf = [(s * w / 2, d) for d in ds for s in (-1, 1)]
    # neighbours: the slots either side share our lines; openings lie on the lane-parallel dock face, so an
    # angled neighbour's opening is staggered along the slot axis by w * cot(alpha) (sign by the lane direction)
    lane_u, lane_d = side * math.sin(alpha), -math.cos(alpha)  # lane direction (rig heading at set-up), box frame
    obstacles, nb_corners = [], []
    trailer_hw = rig["trailer"]["width"] / 2
    for s_name, sgn in (("left", -1), ("right", 1)):
        n = lp["neighbours"].get(s_name)
        if not n:
            continue
        # neighbour opening = ours shifted along the dock face (lane line) to u = sgn * w
        t = sgn * w / lane_u  # lane-line parameter that moves u by sgn * w
        d_open = t * lane_d
        L = TRAILER_BODY[n["trailer"]]
        free = max(0.0, w / 2 - trailer_hw - 0.05)
        cu = sgn * w + n["lat"] * min(free, 0.3)
        cd = d_open + D - n["gap"] - L / 2
        yaw = wrap(wyaw + math.pi + n["yaw"])  # parked nose out
        obstacles.append({"type": "rect", "center": bf.to_world(cu, cd), "yaw": yaw, "half_length": L / 2,
                          "half_width": trailer_hw, "kind": f"neighbour_{n['trailer']}ft"})
        for a in (-1, 1):
            for b in (-1, 1):
                nb_corners.append((cu + a * trailer_hw, cd + b * L / 2))
    if lp.get("bollards"):  # poles along both sides of the slot, outside the lines (and any neighbour)
        off, gap = lp["bollards"]
        n_b = int(D // gap) + 1
        for sgn in (-1, 1):
            if (("left", "right")[sgn > 0]) in lp["neighbours"]:
                continue
            for k in range(n_b):
                u, d = sgn * (w / 2 + off), k * gap
                obstacles.append({"type": "rect", "center": bf.to_world(u, d), "yaw": wyaw, "half_length": 0.2,
                                  "half_width": 0.2, "kind": "bollard"})
                nb_corners.append((u, d))
    spec = base
    spec["name"] = name
    spec["status"] = "generated"
    spec["world_origin"] = {"x": None, "z": None, "yaw": None}
    spec["box"] = box
    spec["cones"] = {"radius": cr, "positions": [bf.to_world(u, d) for u, d in cones_bf]}
    spec["obstacles"] = obstacles
    spec.pop("obstacles_world", None)
    spec["layout"] = {k: lp[k] for k in ("width", "depth", "angle_deg", "side", "cones", "front_room")}
    spec["layout"]["neighbours"] = {k: v["trailer"] for k, v in lp["neighbours"].items()}
    spec["layout"]["bollards"] = lp.get("bollards")
    x, z, yaw, hitch = setup_pose(spec, side, alpha, lp["R"], lp["lead_in"])
    spec["start"] = {"tractor_rear_axle": [x, z], "tractor_yaw": yaw, "hitch": hitch}
    spec["checkpoints"]["C1"]["min_yaw_change"] = alpha / 2  # trained: 45 deg of a 90 deg swing
    c3 = spec["checkpoints"]["C3"]
    c3["min_depth"] = D - 1.5
    c3["max_lateral"] = c3_tolerance(w, lp["cones"] == "lines", rig["trailer"]["width"], cr)
    spec["yard"] = {"polygon": _yard(lp, spec, bf, cones_bf, nb_corners)}
    return spec


def _yard(lp, spec, bf, cones_bf, nb_corners):
    """Yard polygon (scenario frame): a rectangle in the lane frame around everything that must fit, with margins."""
    rig = spec["rig"]
    x, z = spec["start"]["tractor_rear_axle"]
    f = fwd(spec["start"]["tractor_yaw"])  # lane direction
    su, sd = bf.from_world((x, z))
    # lane frame in box-frame coords: a = along the lane (rig heading), n = across toward the box side
    fb = bf.from_world((bf.o[0] + f[0], bf.o[1] + f[1]))
    au, ad = fb
    nu, nd = -ad, au  # perpendicular; choose the sign that points from the lane to the box opening
    if (0 - su) * nu + (0 - sd) * nd < 0:
        nu, nd = -nu, -nd

    def lane(u, d):
        return ((u - su) * au + (d - sd) * ad, (u - su) * nu + (d - sd) * nd)

    w, D = spec["box"]["width"], spec["box"]["depth"]
    pts = [(s * w / 2, d) for s in (-1, 1) for d in (0.0, D)] + list(cones_bf) + list(nb_corners)
    lp_pts = [lane(u, d) for u, d in pts]
    along = [p[0] for p in lp_pts]
    across = [p[1] for p in lp_pts]
    t = rig["tractor"]
    front = t["L1"] + t["front_overhang"]
    a_hi = max(max(along), front) + lp["ahead_margin"]
    a_lo = min(min(along), -(rig["trailer"]["L2"] + rig["trailer"]["rear_overhang"] + 1.0)) - lp["behind_margin"]
    n_hi = max(across) + lp["back_margin"]
    n_lo = -lp["front_room"]
    corners = [(a_lo, n_lo), (a_hi, n_lo), (a_hi, n_hi), (a_lo, n_hi)]
    if lp["slant"]:  # slant the far (front) edge about the set-up point
        k = math.tan(lp["slant"])
        corners[0] = (a_lo, min(n_lo - k * a_lo, -4.0))
        corners[1] = (a_hi, min(n_lo - k * a_hi, -4.0))
    poly = corners
    if lp["notch"]:  # cut a corner that nothing needs: the back corner on the far side of the box from the rig
        box_lo = min(along) - 2.0
        if box_lo - a_lo > 6.0:
            cut_a = a_lo + (box_lo - a_lo) * (0.3 + 0.5 * lp["notch_seed"])
            cut_n = max(across) - (max(across) - 0.0) * 0.5
            poly = [corners[0], corners[1], corners[2], (cut_a, n_hi), (cut_a, cut_n), (a_lo, cut_n)]
    out = []
    for a, n in poly:  # lane -> box -> world
        u = su + a * au + n * nu
        d = sd + a * ad + n * nd
        out.append([round(v, 4) for v in bf.to_world(u, d)])
    return out


def sample_spec(rng: random.Random, dist: LayoutDist | None = None, base=None, name=None):
    lp = sample_params(rng, dist)
    return build_spec(lp, base, name or "slot")


def scenario_from_spec(spec, device="cpu"):
    """lofisim Scenario from a spec dict (load_scenario takes dicts as well as paths)."""
    return S.load_scenario(spec, device)


def canonical_spec(spec):
    """Copy of spec with every geometry in the box frame: opening at (0, 0), into_yaw 0 (into = -z), u = +x."""
    out = copy.deepcopy(spec)
    bf = BoxFrame(spec["box"])

    def p(q):
        return _canon_pt(bf, q)
    out["box"] = dict(spec["box"], opening_center=[0.0, 0.0], into_yaw=0.0)
    out["yard"] = {"polygon": [p(q) for q in spec["yard"]["polygon"]]}
    out["cones"] = dict(spec["cones"], positions=[p(q) for q in spec["cones"]["positions"]])
    origin = (bf.o[0], bf.o[1], bf.yaw)
    out["obstacles"] = [S.obstacle_from_world(o, origin) for o in S.obstacles_of(spec)]
    out.pop("obstacles_world", None)
    st = spec["start"]
    out["start"] = {"tractor_rear_axle": p(st["tractor_rear_axle"]), "tractor_yaw": wrap(st["tractor_yaw"] - bf.yaw),
                    "hitch": st["hitch"]}
    out["world_origin"] = {"x": None, "z": None, "yaw": None}
    return out


def _canon_pt(bf, q):
    # canonical (x, z) = (u, -depth): into_yaw 0 means into = (0, -1), right = (1, 0)
    u, d = bf.from_world(q)
    return [u, -d]


def family(spec):
    """Family labels of a generated spec (or the trained layout): angle, side, width class, neighbours."""
    lay = spec.get("layout") or {}
    angle = lay.get("angle_deg", 90.0)
    side = lay.get("side") or ("driver" if side_of(spec) > 0 else "blind")
    w = spec["box"]["width"]
    nb = len(lay.get("neighbours", {})) if lay else len([o for o in spec.get("obstacles") or []])
    return {"angle": "90" if abs(angle - 90) < 1e-6 else "angled", "side": side,
            "width": "narrow" if w < 3.7 else ("standard" if w < 4.3 else "wide"),
            "neighbours": {0: "none", 1: "one", 2: "both"}.get(nb, "both")}


def draw(spec, ax, pose=None):
    """Top-down sketch of a spec (matplotlib axes)."""
    import matplotlib.patches as mp
    poly = spec["yard"]["polygon"]
    ax.add_patch(mp.Polygon(poly, closed=True, fill=False, ec="k"))
    bf = BoxFrame(spec["box"])
    w, D = spec["box"]["width"], spec["box"]["depth"]
    ln = [bf.to_world(u, d) for u, d in ((-w / 2, 0), (-w / 2, D), (w / 2, D), (w / 2, 0))]
    ax.plot([q[0] for q in ln], [q[1] for q in ln], "b-")
    for c in spec["cones"]["positions"]:
        ax.add_patch(mp.Circle(c, spec["cones"]["radius"], color="orange"))
    for o in S.obstacles_of(spec):
        if o["type"] == "rect":
            import torch
            cs = S.corners(torch.tensor([*o["center"], o["yaw"], o["half_length"], o["half_width"]])).tolist()
            ax.add_patch(mp.Polygon(cs, closed=True, color="grey", alpha=0.6))
        else:
            ax.add_patch(mp.Circle(o["center"], o["radius"], color="grey"))
    x, z, yaw, _ = pose or (spec["start"]["tractor_rear_axle"] + [spec["start"]["tractor_yaw"], 0.0])
    f = fwd(yaw)
    ax.arrow(x, z, 5 * f[0], 5 * f[1], width=0.6, color="g")
    L2 = spec["rig"]["trailer"]["L2"]
    ax.plot([x, x - (L2 + 3) * f[0]], [z, z - (L2 + 3) * f[1]], "g-", lw=3)
    ax.set_aspect("equal")
    ax.invert_yaxis()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--png", default="layouts.png")
    ap.add_argument("--yaml", help="also write the first spec to this YAML path")
    a = ap.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = random.Random(a.seed)
    cols = 4
    rows = math.ceil(a.n / cols)
    fig, axs = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    for i, ax in enumerate(getattr(axs, "flat", [axs])):
        if i >= a.n:
            ax.axis("off")
            continue
        sp = canonical_spec(sample_spec(rng))
        draw(sp, ax)
        f = family(sp)
        ax.set_title(f"{sp['layout']['angle_deg']:.0f}deg {f['side']} w{sp['box']['width']:.1f} "
                     f"D{sp['box']['depth']:.1f} nb{f['neighbours']}", fontsize=8)
        if i == 0 and a.yaml:
            Path(a.yaml).write_text(yaml.safe_dump(sp, sort_keys=False))
    fig.tight_layout()
    fig.savefig(a.png, dpi=80)
    print("wrote", a.png)


if __name__ == "__main__":
    main()
