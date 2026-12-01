"""Slot layouts with extra static obstacles, for the obstacle-aware expert (rl/expert/train_obst.py).

    specs = obstacle_specs(n, seed)            # lofisim.slots layouts (canonical frame) + obstacles
    pool = lofisim.multi.LayoutPool(specs, device, max_obstacles=24)

On top of lofisim.slots.LayoutDist (neighbouring parked trailers, bollards, tight yards): per layout
  - 0..mouth_max obstacles beside the box mouth: parked trailers / containers parallel to the box, lateral gap
    0.5-5 m from the box line, centre depth -3..18 m past the opening, either side;
  - 0..yard_max random yard objects (trailers, containers, dumpsters, poles: rl.expert.anywhere sizes) anywhere
    in the yard.
None overlaps the box (grown 0.5 m), another obstacle (0.5 m) or the rig at its set-up pose (1.0 m). Circles are
kept as circles here (LayoutPool turns them into bounding squares).
"""
import copy
import math
import random

import torch

from . import kinematics as K
from . import scenario as S
from .slots import LayoutDist, base_spec, canonical_spec, sample_spec

KINDS = (("trailer", 0.35, ("rect", 8.1, 1.3)), ("container40", 0.15, ("rect", 6.1, 1.22)),
         ("container20", 0.15, ("rect", 3.03, 1.22)), ("pole", 0.25, ("circle", 0.15, 0.4)),
         ("dumpster", 0.10, ("rect", 1.0, 0.9)))


def _as_rect(o, grow=0.0):
    if o["type"] == "rect":
        return torch.tensor([[*o["center"], o["yaw"], o["half_length"] + grow, o["half_width"] + grow]])
    r = o["radius"] + grow
    return torch.tensor([[*o["center"], 0.0, r, r]])


def add_obstacles(cspec, rng, mouth_max=2, yard_max=4, tries=60):
    """Copy of a canonical spec (box opening at the origin, into = -z) with extra obstacles appended."""
    out = copy.deepcopy(cspec)
    sc = S.load_scenario(out)
    w, D = sc.box_width / 2, sc.box_depth
    box = torch.tensor([[0.0, -D / 2, 0.0, D / 2 + 0.5, w + 0.5]])
    st = out["start"]
    p = K.ParamRanges.nominal(out["rig"]).sample(1, "cpu")
    rig = sc.rects(torch.tensor([[*st["tractor_rear_axle"], st["tractor_yaw"], st["hitch"], 0.0, 0.0]]), p)[0]
    lo, hi = sc.polygon.min(0).values.tolist(), sc.polygon.max(0).values.tolist()
    have = list(S.obstacles_of(out))
    new = []

    def ok(o):
        if not bool(S.in_polygon(torch.tensor(o["center"]), sc.polygon)):
            return False
        r = _as_rect(o)
        if float(S.rect_rect_clearance(r, box)[0, 0]) <= 0 or float(S.rect_rect_clearance(rig, r).min()) <= 1.0:
            return False
        g = _as_rect(o, 0.5)
        return all(float(S.rect_rect_clearance(g, _as_rect(q))[0, 0]) > 0 for q in have + new)

    for kind_n, mouth in ((rng.randint(0, mouth_max), True), (rng.randint(0, yard_max), False)):
        for _ in range(kind_n):
            for _ in range(tries):
                kind = rng.choices(KINDS, weights=[k[1] for k in KINDS])[0]
                shape = kind[2]
                if mouth:
                    if shape[0] != "rect":
                        continue
                    side = rng.choice((-1, 1))
                    u = side * (w + rng.uniform(0.5, 5.0) + shape[2])
                    d = rng.uniform(-3.0, 18.0)
                    o = {"type": "rect", "center": [u, -d], "yaw": rng.choice((0.0, math.pi)) + rng.uniform(-.1, .1),
                         "half_length": shape[1], "half_width": shape[2]}
                else:
                    c = [rng.uniform(lo[0], hi[0]), rng.uniform(lo[1], hi[1])]
                    o = ({"type": "rect", "center": c, "yaw": rng.uniform(-math.pi, math.pi),
                          "half_length": shape[1], "half_width": shape[2]} if shape[0] == "rect" else
                         {"type": "circle", "center": c, "radius": rng.uniform(*shape[1:])})
                o["kind"] = kind[0]
                if ok(o):
                    new.append(o)
                    break
    out["obstacles"] = list(out.get("obstacles") or []) + new
    return out


def obstacle_specs(n, seed=0, dist: LayoutDist | None = None, include_trained=True, p_obst=0.8, **kw):
    """[trained layout (+ obstacles)] + n random slot layouts, a fraction p_obst of them with extra obstacles."""
    rng = random.Random(seed)
    base = base_spec()
    specs = ([copy.deepcopy(base)] if include_trained else []) + \
        [sample_spec(rng, dist or LayoutDist(), base, name=f"obst_{seed}_{i}") for i in range(n)]
    out = []
    for i, sp in enumerate(specs):
        c = canonical_spec(sp)
        out.append(add_obstacles(c, rng, **kw) if (i > 0 or not include_trained) and rng.random() < p_obst else c)
    return out
