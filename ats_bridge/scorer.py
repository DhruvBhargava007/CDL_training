"""Attempt scorer: checkpoints, penalties, rescues, failures, pull-ups, final error, CDL-style score. Pure Python,
streaming.

Rules (CLAUDE.md "The scenario", INTERFACES.md "Rules: recover first"); the same as lofisim.DockEnv, row by row:
  rules="recover" (default): penalty events (kind "penalty", reason pull_up / encroachment / jackknife) cost
    points from the spec's `penalties`; an encroachment is one contact episode (any footprint over the yard line or
    a box line, or touching a cone), counted when it starts. A rescue (kind "rescue", reason hard_hitch / pullups /
    segment_time; `to` = the checkpoint to return to) sets status "failed": the caller brings the rig back to that
    checkpoint and calls resume(); rows fed meanwhile are ignored and attempt time does not run. The attempt ends
    on success, timeout or a hard stop (kind "hard_stop": a footprint corner more than hard_stop.yard_margin
    outside the yard). result()["score"] = penalty points + final position points (final_lateral_per_m * |lateral|
    + final_heading_per_rad * |heading|).
  rules="terminate" (before 2026-11-25): boundary, cone and jackknife are failures (status "failed", caller
    reloads the previous checkpoint and calls resume()); pull-ups are counted only.

Route mode (dock from anywhere, 2026-11-30): rows written by the deploy runners carry `cmd.route` (1 while the
autopilot / tracker drives the route to the set-up pose, 0 after the handoff to the expert / coach). The first row
with that column switches the scorer to route mode: C0 = wherever the attempt begins (its event logs the tractor
pose), C1 = set-up done (the first row with cmd.route 0, whatever the spec's C1 type), C2 / C3 unchanged. While
routing, direction changes are not pull-ups and only the hard-hitch rescue applies; encroachments and jackknife
warnings still count. The time limit applies to the time after the set-up (result: setup_s, dock_time_s; time_s
is the whole attempt). Rows without cmd.route (older logs) score exactly as before. A row whose cmd.route is
missing (e.g. a driver stop() in between) keeps the current phase.

Obstacles: a spec with `obstacles` (scenario frame; {type: rect, center: [x, z], yaw, half_length, half_width} or
{type: circle, center: [x, z], radius}) counts touching one as an encroachment (detail "<body>:obstacle<i>"), and
as a failure "cone" (detail "<body>:obstacle<i>", as lofisim.DockEnv) with rules="terminate".

Conventions (see INTERFACES.md): everything is computed in the scenario frame. Body footprints are
rectangles built from the config-event wheel and hook positions plus the YAML overhangs and widths
(the SDK does not report body lengths). Paused frames advance neither time nor any state.
"""
import math
from dataclasses import dataclass
from pathlib import Path

import yaml

from .geometry import local_to_world, rig_params, wrap
from .recorder import load

MOVE_SPEED = 0.05  # m/s; slower motion is ignored by pull-up detection
MOVE_DIST = 0.25  # m in one direction before it counts as motion
MAX_WALL_DT = 0.5  # s; caps the wall-clock fallback when simulation time is missing or restarts


class ScoringError(ValueError):
    pass


def load_scenario(path) -> dict:
    spec = yaml.safe_load(Path(path).read_text())
    need = {"name", "rig", "yard", "box", "cones", "start", "checkpoints", "failure"}
    if not isinstance(spec, dict) or need - spec.keys():
        raise ScoringError(f"{path}: not a scenario spec (needs {sorted(need)})")
    return spec


def to_local(x, z, yaw, px, pz):
    """Inverse of geometry.local_to_world."""
    c, s, dx, dz = math.cos(yaw), math.sin(yaw), px - x, pz - z
    return c * dx - s * dz, s * dx + c * dz


@dataclass(frozen=True)
class Rig:
    """Body-local z of each footprint end (+z is backward), relative to the logged pose origin."""
    tractor_front: float
    tractor_rear: float
    tractor_axle: float
    tractor_half: float
    trailer_front: float
    trailer_rear: float
    trailer_axle: float
    trailer_half: float

    @classmethod
    def build(cls, spec: dict, configs: dict | None) -> "Rig":
        """From config events, or (configs=None) from the spec with axle-centre poses."""
        tr, tl = spec["rig"]["tractor"], spec["rig"]["trailer"]
        if configs is None:
            p = {"L1": tr["L1"], "L2": tl["L2"], "tractor_rear_z": 0.0, "trailer_axle_z": 0.0}
        else:
            try:
                p = rig_params(configs)
            except (KeyError, ValueError) as e:
                raise ScoringError(f"rig geometry missing from config events ({e}); is a trailer attached?") from e
        a, b = p["tractor_rear_z"], p["trailer_axle_z"]
        return cls(a - p["L1"] - tr["front_overhang"], a + tr["rear_overhang"], a, tr["width"] / 2,
                   b - p["L2"] - tl["front_overhang"], b + tl["rear_overhang"], b, tl["width"] / 2)


@dataclass(frozen=True)
class Body:
    """Oriented rectangle in the scenario frame."""
    x: float
    z: float
    yaw: float
    front: float
    rear: float
    half: float

    def point(self, lx, lz):
        return local_to_world(self.x, self.z, self.yaw, lx, lz)

    def corners(self):
        return [self.point(lx, lz) for lx, lz in ((-self.half, self.front), (self.half, self.front),
                                                  (self.half, self.rear), (-self.half, self.rear))]

    def touches_circle(self, cx, cz, r):
        lx, lz = to_local(self.x, self.z, self.yaw, cx, cz)
        return math.hypot(max(abs(lx) - self.half, 0), max(self.front - lz, lz - self.rear, 0)) <= r


def inside(poly, x, z):
    hit = False
    for (x1, z1), (x2, z2) in zip(poly, poly[1:] + poly[:1]):
        if (z1 > z) != (z2 > z) and x < (x2 - x1) * (z - z1) / (z2 - z1) + x1:
            hit = not hit
    return hit


def _cross(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _intersect(a, b, c, d):
    return _cross(a, b, c) * _cross(a, b, d) < 0 and _cross(c, d, a) * _cross(c, d, b) < 0


def contained(poly, corners):
    """Every part of the rectangle is in the polygon (which may be concave)."""
    return (all(inside(poly, *p) for p in corners)
            and not any(_intersect(a, b, c, d) for a, b in zip(poly, poly[1:] + poly[:1])
                        for c, d in zip(corners, corners[1:] + corners[:1])))


RULE_DEFAULTS = {  # for specs without these sections; mirrors lofisim.scenario.RULE_DEFAULTS
    "penalties": {"pullup": 1, "encroachment": 1, "jackknife": 1, "final_lateral_per_m": 2.0,
                  "final_heading_per_rad": 5.0},
    "rescue": {"max_pullups_per_segment": 4, "max_segment_s": 120.0, "hard_hitch": math.pi / 2},
    "hard_stop": {"yard_margin": 5.0},
}


def rules_of(spec: dict) -> dict:
    f = spec["failure"]
    out = {"jackknife_warn": f.get("jackknife_warn", f["max_hitch"]), "time_limit_s": f["time_limit_s"]}
    for sec, d in RULE_DEFAULTS.items():
        out.update({**d, **(spec.get(sec) or {})})
    return out


def _seg_point_dist(p, a, b):
    ab = (b[0] - a[0], b[1] - a[1])
    n = ab[0] ** 2 + ab[1] ** 2
    t = 0.0 if n == 0 else max(0.0, min(1.0, ((p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1]) / n))
    return math.dist(p, (a[0] + t * ab[0], a[1] + t * ab[1]))


def outside_distance(poly, p):
    if inside(poly, *p):
        return 0.0
    return min(_seg_point_dist(p, a, b) for a, b in zip(poly, poly[1:] + poly[:1]))


def box_lines(spec):
    """Left side, right side, back line of the painted box (scenario frame), as in lofisim.scenario.box_lines."""
    b = spec["box"]
    w, D = b["width"] / 2, b["depth"]
    def p(u, d):  # u right of the into direction, d past the opening
        return local_to_world(*b["opening_center"], b["into_yaw"], u, -d)
    return [("box_left", p(-w, 0), p(-w, D)), ("box_right", p(w, 0), p(w, D)), ("box_back", p(-w, D), p(w, D))]


def body_overlaps_rect(body, cx, cz, yaw, hl2, hw2):
    """Separating-axis test of the filled body rectangle against an oriented rectangle (lofisim yaw convention:
    half_length along forward = (-sin yaw, -cos yaw), half_width along left). Touching counts."""
    f1 = (-math.sin(body.yaw), -math.cos(body.yaw))
    l1 = (-math.cos(body.yaw), math.sin(body.yaw))
    f2 = (-math.sin(yaw), -math.cos(yaw))
    l2 = (-math.cos(yaw), math.sin(yaw))
    c1 = body.point(0, (body.front + body.rear) / 2)
    hl1, hw1 = (body.rear - body.front) / 2, body.half
    d = (cx - c1[0], cz - c1[1])
    for ax in (f1, l1, f2, l2):
        r1 = hl1 * abs(f1[0] * ax[0] + f1[1] * ax[1]) + hw1 * abs(l1[0] * ax[0] + l1[1] * ax[1])
        r2 = hl2 * abs(f2[0] * ax[0] + f2[1] * ax[1]) + hw2 * abs(l2[0] * ax[0] + l2[1] * ax[1])
        if abs(d[0] * ax[0] + d[1] * ax[1]) > r1 + r2:
            return False
    return True


def scenario_obstacles(spec):
    """spec `obstacles` (scenario frame) plus `obstacles_world` (ATS world frame, e.g. ats_map.scenario's game
    obstacles) converted with world_origin, as lofisim.scenario.obstacles_of (pure Python here), plus the soft course
    markers `soft_obstacles` / `soft_obstacles_world` (cones; lofisim ignores them, the scorer counts contact)."""
    out = [dict(o) for o in (spec.get("obstacles") or []) + (spec.get("soft_obstacles") or [])]
    o = spec.get("world_origin") or {}
    world = (spec.get("obstacles_world") or []) + (spec.get("soft_obstacles_world") or [])
    if world and None not in (o.get("x"), o.get("z"), o.get("yaw")):
        ox, oz, oyaw = float(o["x"]), float(o["z"]), float(o["yaw"])
        for ob in world:
            x, z = to_local(ox, oz, oyaw, *map(float, ob["center"]))
            q = dict(ob, center=[x, z])
            if q.get("type", "rect") == "rect":
                q["yaw"] = wrap(float(ob.get("yaw", 0.0)) - oyaw)
            out.append(q)
    return out


def _reach(ob):
    if ob.get("type", "rect") == "circle":
        return float(ob["radius"])
    return math.hypot(float(ob["half_length"]), float(ob["half_width"]))


def body_touches_obstacle(body, ob):
    """ob: a spec `obstacles` entry (rect or circle, scenario frame)."""
    cx, cz = map(float, ob["center"])
    kind = ob.get("type", "rect")
    if kind == "circle":
        return body.touches_circle(cx, cz, float(ob["radius"]))
    if kind == "rect":
        return body_overlaps_rect(body, cx, cz, float(ob.get("yaw", 0.0)), float(ob["half_length"]),
                                  float(ob["half_width"]))
    raise ScoringError(f"unknown obstacle type {kind!r}")


def body_overlaps_segment(body, a, b):
    """Separating-axis test of the filled rectangle against a segment (touching counts)."""
    ax_f = (-math.sin(body.yaw), -math.cos(body.yaw))
    ax_l = (-math.cos(body.yaw), math.sin(body.yaw))
    c = body.point(0, (body.front + body.rear) / 2)
    hl, hw = (body.rear - body.front) / 2, body.half
    d = (b[0] - a[0], b[1] - a[1])
    n = math.hypot(*d) or 1e-9
    for ax, r in ((ax_f, hl), (ax_l, hw), ((-d[1] / n, d[0] / n), None)):
        pc = c[0] * ax[0] + c[1] * ax[1]
        if r is None:
            r = hl * abs(ax_f[0] * ax[0] + ax_f[1] * ax[1]) + hw * abs(ax_l[0] * ax[0] + ax_l[1] * ax[1])
        pa, pb = a[0] * ax[0] + a[1] * ax[1], b[0] * ax[0] + b[1] * ax[1]
        if max(pa, pb) < pc - r or min(pa, pb) > pc + r:
            return False
    return True


class Scorer:
    """Feed flattened rows in order; feed() returns the events it caused.

    Status: running, failed (waiting for the reset: after a failure with rules="terminate", after a rescue with
    rules="recover"; call resume() once the rig is back at reset_checkpoint), done.
    frame="world" maps ATS coordinates through world_origin; frame="scenario" takes poses as they are.
    """

    def __init__(self, spec: dict, rig: Rig | None, frame="world", rules="recover"):
        if frame not in ("world", "scenario"):
            raise ScoringError(f"unknown frame {frame!r}")
        if rules not in ("recover", "terminate"):
            raise ScoringError(f"unknown rules {rules!r}")
        self.rules, self.rule = rules, rules_of(spec)
        self.lines = box_lines(spec)
        self.penalties, self.rescues_log = [], []
        self.encroachments = self.jackknifes = self.rescues = 0
        self.seg_pull_ups, self.seg_t = 0, 0.0
        self.contact = self.jack_on = False
        o = spec.get("world_origin") or {}
        self.origin = tuple(o.get(k) for k in ("x", "z", "yaw"))
        if frame == "scenario":
            self.origin = (0.0, 0.0, 0.0)
        elif None in self.origin:
            raise ScoringError(f"{spec['name']}: world_origin is null, so ATS poses cannot be mapped to the "
                               "scenario. Survey the yard and fill it in, or use frame 'scenario' if the "
                               "poses are already in scenario coordinates.")
        self.spec, self.rig, self.frame = spec, rig, frame
        self.poly = [tuple(map(float, p)) for p in spec["yard"]["polygon"]]
        box, start = spec["box"], spec["start"]
        self.target_yaw = wrap(box["into_yaw"] + math.pi)  # trailer faces out of the box
        self.start_yaw = start["tractor_yaw"] + start["hitch"]
        self.ids = list(spec["checkpoints"])
        self.status, self.outcome = "running", None
        self.t = 0.0
        self.passed = -1
        self.checkpoints, self.failures = [], []
        self.pull_ups = 0
        self.frames = self.paused_frames = self.invalid_frames = 0
        self.final = self.start_error = None
        self.resets = 0
        self.obstacles = scenario_obstacles(spec)  # obstacles_world too (game obstacles, deploy.auto)
        self._ob_reach = [_reach(o) for o in self.obstacles]
        self.route_mode = self.routing = False  # see "Route mode" above
        self.setup_t = None
        self.pose = None  # tractor rear axle (x, z, yaw, hitch), scenario frame, of the latest valid row
        self._clear()

    def _clear(self):
        self.prev = None  # last unpaused row
        self.prev_xz = None
        self.dir, self.run, self.hold, self.was_ok = 0, 0.0, 0.0, False
        self.seg_pull_ups, self.seg_t = 0, 0.0
        self.contact = self.jack_on = False

    @property
    def reset_checkpoint(self) -> str:
        """Checkpoint to reload after a failure."""
        return self.ids[max(self.passed, 0)]

    def resume(self):
        """Continue after the previous checkpoint has been reloaded. Attempt time keeps accumulating."""
        if self.status == "done":
            raise ScoringError("attempt already finished")
        self.status = "running"
        if self.rules == "recover":
            self.rescues += 1
        else:
            self.resets += 1
        self._clear()

    def _dt(self, row):
        p = self.prev
        if p is None:
            return 0.0
        a, b = p.get("paused_sim_us"), row.get("paused_sim_us")
        if a is not None and b is not None and b >= a and not row.get("timer_restart"):
            return (b - a) / 1e6
        a, b = p.get("wall_us"), row.get("wall_us")
        return min(max((b - a) / 1e6, 0.0), MAX_WALL_DT) if a is not None and b is not None else 0.0

    def _bodies(self, row):
        out = []
        for body in ("truck", "trailer"):
            q = [row.get(f"{body}.world.placement.{k}") for k in ("x", "z", "yaw")]
            if any(v is None or not math.isfinite(v) for v in q):
                return None
            x, z = to_local(*self.origin, q[0], q[1])
            out.append((x, z, wrap(q[2] - self.origin[2])))
        if row.get("trailer.connected") is False:
            return None
        r = self.rig
        return (Body(*out[0], r.tractor_front, r.tractor_rear, r.tractor_half),
                Body(*out[1], r.trailer_front, r.trailer_rear, r.trailer_half))

    def in_box(self, x, z):
        """(lateral, depth) in the box frame."""
        b = self.spec["box"]
        lx, lz = to_local(*b["opening_center"], b["into_yaw"], x, z)
        return lx, -lz

    def feed(self, row: dict) -> list[dict]:
        if self.status != "running":
            return []
        self.frames += 1
        if row.get("paused"):
            self.paused_frames += 1
            self.prev = self.prev_xz = None
            return []
        dt = self._dt(row)
        self.t += dt
        self.seg_t += dt
        self.prev = row
        events = []
        rt = row.get("cmd.route")
        if rt is not None:
            self.route_mode, self.routing = True, bool(rt)
        bodies = self._bodies(row)
        if bodies is None:  # still loading, or no trailer: the clock runs but nothing can be judged
            self.invalid_frames += 1
            self.prev_xz, self.hold, self.was_ok = None, 0.0, False
        else:
            tractor, trailer = bodies
            axle = tractor.point(0, self.rig.tractor_axle)
            self.pose = [axle[0], axle[1], tractor.yaw, wrap(trailer.yaw - tractor.yaw)]
            v = self._speed(row, tractor, dt)
            self._pull_ups(v, dt, events)
            lat, depth = self.in_box(*trailer.point(0, trailer.rear))
            if self.start_error is None:
                st, axle = self.spec["start"], tractor.point(0, self.rig.tractor_axle)
                self.start_error = {"distance_m": math.dist(axle, st["tractor_rear_axle"]),
                                    "yaw_rad": wrap(tractor.yaw - st["tractor_yaw"])}
            axle_lat = self.in_box(*trailer.point(0, self.rig.trailer_axle))[0]
            # Same definitions as lofisim: worse of rear centre and axle; heading of the reversing direction.
            self.final = {"lateral_m": max(lat, axle_lat, key=abs),
                          "heading_rad": wrap(self.target_yaw - trailer.yaw), "depth_m": depth}
            if self.rules == "recover":
                self._recover(tractor, trailer, v, dt, lat, depth, events)
                return events
            fail = self._failure(tractor, trailer)
            if fail:
                self._fail(*fail, events)
                if self.timed_t() <= self.spec["failure"]["time_limit_s"]:
                    return events
            else:
                self._checkpoints(trailer, v, dt, lat, depth, events)
        if self.status != "done" and self.timed_t() > self.spec["failure"]["time_limit_s"]:
            self._fail("timeout", None, events)
            self.status, self.outcome = "done", "timeout"
        return events

    def timed_t(self):
        """Time that counts towards the time limit: all of it, or (route mode) the time after the set-up."""
        if not self.route_mode:
            return self.t
        return 0.0 if self.setup_t is None else self.t - self.setup_t

    # ---- recover-first rules
    def _penalty(self, reason, detail, events):
        pts = self.rule[{"pull_up": "pullup"}.get(reason, reason)]
        e = {"kind": "penalty", "reason": reason, "detail": detail, "points": pts, "t": self.t,
             "after": self.ids[self.passed] if self.passed >= 0 else None}
        self.penalties.append(e)
        events.append(e)

    def _encroaching(self, tractor, trailer):
        """First contact found (detail string) or None."""
        cones = self.spec["cones"]
        for name, b in (("tractor", tractor), ("trailer", trailer)):
            if not contained(self.poly, b.corners()):
                return f"{name}:yard"
            for i, (cx, cz) in enumerate(cones["positions"]):
                if b.touches_circle(cx, cz, cones["radius"]):
                    return f"{name}:cone{i}"
            for line, a, c in self.lines:
                if body_overlaps_segment(b, a, c):
                    return f"{name}:{line}"
            bx, bz = b.point(0, (b.front + b.rear) / 2)
            br = math.hypot((b.rear - b.front) / 2, b.half) + 0.01
            for i, ob in enumerate(self.obstacles):
                if math.dist((bx, bz), ob["center"]) > br + self._ob_reach[i]:
                    continue
                if body_touches_obstacle(b, ob):
                    return f"{name}:obstacle{i}"
        return None

    def _recover(self, tractor, trailer, v, dt, lat, depth, events):
        ru = self.rule
        hit = self._encroaching(tractor, trailer)
        if hit and not self.contact:
            self.encroachments += 1
            self._penalty("encroachment", hit, events)
        self.contact = hit is not None
        hitch = abs(wrap(trailer.yaw - tractor.yaw))
        jk = hitch > ru["jackknife_warn"]
        if jk and not self.jack_on:
            self.jackknifes += 1
            self._penalty("jackknife", None, events)
        self.jack_on = jk
        for name, b in (("tractor", tractor), ("trailer", trailer)):
            if any(outside_distance(self.poly, p) > ru["yard_margin"] for p in b.corners()):
                e = {"kind": "hard_stop", "reason": "hard_stop", "detail": name, "t": self.t}
                self.failures.append(e)
                events.append(e)
                self.status, self.outcome = "done", "hard_stop"
                return
        self._checkpoints(trailer, v, dt, lat, depth, events)
        if self.status == "done":
            return
        if self.timed_t() >= ru["time_limit_s"] - 1e-4:  # as lofisim
            self._fail("timeout", None, events)
            self.status, self.outcome = "done", "timeout"
            return
        why = ("hard_hitch" if hitch > ru["hard_hitch"] else None if self.routing else
               "pullups" if self.seg_pull_ups >= ru["max_pullups_per_segment"] else
               "segment_time" if self.seg_t >= ru["max_segment_s"] - 1e-4 else None)
        if why:
            e = {"kind": "rescue", "reason": why, "to": self.reset_checkpoint, "t": self.t,
                 "segment_pull_ups": self.seg_pull_ups, "segment_s": self.seg_t}
            self.rescues_log.append(e)
            events.append(e)
            self.status = "failed"

    @property
    def penalty_points(self) -> float:
        r = self.rule
        return r["pullup"] * self.pull_ups + r["encroachment"] * self.encroachments + r["jackknife"] * self.jackknifes

    def score(self) -> dict:
        """CDL-style points: penalties so far plus the final position points of the latest pose."""
        r, f = self.rule, self.final or {}
        final = (r["final_lateral_per_m"] * abs(f.get("lateral_m", 0.0)) +
                 r["final_heading_per_rad"] * abs(f.get("heading_rad", 0.0))) if f else 0.0
        return {"penalties": self.penalty_points, "final_position": final, "total": self.penalty_points + final}

    def _speed(self, row, tractor, dt):
        v, xz = row.get("truck.speed"), tractor.point(0, self.rig.tractor_axle)
        prev, self.prev_xz = self.prev_xz, xz
        if v is not None and math.isfinite(v):
            return v
        if prev is None or dt <= 0:
            return 0.0
        dx, dz = xz[0] - prev[0], xz[1] - prev[1]
        return (-math.sin(tractor.yaw) * dx - math.cos(tractor.yaw) * dz) / dt

    def _pull_ups(self, v, dt, events):
        """Forward motion after reverse motion; needs MOVE_DIST of travel, so jitter and stops do not count."""
        if self.routing:  # the route to the set-up is not part of the backing: no pull-ups
            self.dir, self.run = 0, 0.0
            return
        if abs(v) < MOVE_SPEED:
            return
        step = v * dt
        self.run = step if self.run * step < 0 else self.run + step
        if abs(self.run) < MOVE_DIST:
            return
        d = 1 if self.run > 0 else -1
        if d == 1 and self.dir == -1:
            self.pull_ups += 1
            self.seg_pull_ups += 1
            if self.rules == "recover":
                self._penalty("pull_up", None, events)
            else:
                events.append({"kind": "pull_up", "t": self.t})
        self.dir = d

    def _failure(self, tractor, trailer):
        f = self.spec["failure"]
        for name, b in (("tractor", tractor), ("trailer", trailer)):
            if not contained(self.poly, b.corners()):
                return "boundary", name
            for i, (cx, cz) in enumerate(self.spec["cones"]["positions"]):
                if b.touches_circle(cx, cz, self.spec["cones"]["radius"]):
                    return "cone", f"{name}:cone{i}"
            bx, bz = b.point(0, (b.front + b.rear) / 2)
            br = math.hypot((b.rear - b.front) / 2, b.half) + 0.01
            for i, ob in enumerate(self.obstacles):
                if math.dist((bx, bz), ob["center"]) > br + self._ob_reach[i]:
                    continue
                if body_touches_obstacle(b, ob):
                    return "cone", f"{name}:obstacle{i}"  # as lofisim.DockEnv (terminate)
        if abs(wrap(trailer.yaw - tractor.yaw)) > f["max_hitch"]:
            return "jackknife", None
        return None

    def _fail(self, reason, detail, events):
        e = {"kind": "failure", "reason": reason, "detail": detail, "t": self.t,
             "after": self.ids[self.passed] if self.passed >= 0 else None}
        self.failures.append(e)
        events.append(e)
        self.status = "failed"

    def _checkpoints(self, trailer, v, dt, lat, depth, events):
        while self.passed + 1 < len(self.ids):
            cid = self.ids[self.passed + 1]
            if not self._reached(self.spec["checkpoints"][cid], trailer, v, dt, lat, depth):
                return
            self.passed += 1
            self.seg_pull_ups, self.seg_t = 0, 0.0
            e = {"kind": "checkpoint", "id": cid, "t": self.t}
            if self.pose is not None and self.passed <= 1:  # C0: where the attempt began; C1: the set-up pose
                e["pose"] = [round(v, 4) for v in self.pose]
            if self.route_mode and self.passed == 1:
                self.setup_t = self.t
                self.dir, self.run = 0, 0.0
            self.checkpoints.append(e)
            events.append(e)
            dt = 0.0  # do not count this interval twice towards a hold
        self.status, self.outcome = "done", "success"

    def _reached(self, c, trailer, v, dt, lat, depth):
        kind = c["type"]
        if self.route_mode and self.passed == 0:  # C1 in route mode: the set-up is done (handoff)
            return not self.routing
        if kind == "start":
            return True
        if kind == "trailer_swing":  # towards the dock; the wrong way does not count
            need = wrap(self.target_yaw - self.start_yaw)
            turned = wrap(trailer.yaw - self.start_yaw) * (1 if need >= 0 else -1)
            return turned >= c["min_yaw_change"]
        if kind == "trailer_rear_in_box":
            return depth >= c["min_depth"] and abs(lat) < self.spec["box"]["width"] / 2
        if kind == "final_stop":
            ok = (c["min_depth"] <= depth <= self.spec["box"]["depth"] and abs(self.final["lateral_m"]) <= c["max_lateral"]
                  and abs(self.final["heading_rad"]) <= c["max_heading"] and abs(v) <= c["max_speed"])
            self.hold = self.hold + dt if ok and self.was_ok else 0.0  # full intervals only
            self.was_ok = ok
            return ok and self.hold >= c["hold_s"] - 1e-9
        raise ScoringError(f"unknown checkpoint type {kind!r}")

    def result(self) -> dict:
        return {"scenario": self.spec["name"], "scenario_version": self.spec.get("version"),
                "scenario_status": self.spec.get("status"), "frame": self.frame,
                "outcome": self.outcome or ("failed" if self.status == "failed" else "incomplete"),
                "time_s": self.t, "last_checkpoint": self.ids[self.passed] if self.passed >= 0 else None,
                "checkpoints": self.checkpoints, "failures": self.failures, "pull_ups": self.pull_ups,
                "resets": self.resets, "start_error": self.start_error, "final": self.final, "frames": self.frames,
                "paused_frames": self.paused_frames, "invalid_frames": self.invalid_frames, "rules": self.rules,
                "route_mode": self.route_mode, "setup_s": self.setup_t,
                "dock_time_s": self.timed_t() if self.route_mode else self.t,
                **({"penalties": self.penalties, "encroachments": self.encroachments, "jackknifes": self.jackknifes,
                    "rescues": self.rescues, "rescue_events": self.rescues_log, "score": self.score()}
                   if self.rules == "recover" else {})}


NEEDED = ("wall_us", "paused_sim_us", "timer_restart", "paused", "truck.speed", "trailer.connected", "segment",
          "cmd.route",
          *(f"{b}.world.placement.{k}" for b in ("truck", "trailer") for k in ("x", "z", "yaw")))


def score_rows(rows, spec: dict, rig: Rig, frame="world", rules="recover") -> dict:
    """Score one attempt. A change of `segment` (written by the session runner) marks a checkpoint reload or, with
    rules="recover", the end of a rescue drive-back."""
    s, seg = Scorer(spec, rig, frame, rules), None
    for row in rows:
        if seg is not None and row.get("segment") != seg and s.status != "done":
            s.resume()
        seg = row.get("segment")
        s.feed(row)
    return s.result()


def score_file(path, spec: dict, frame="world", rules=None) -> dict:
    """rules None: the attempt metadata's `rules` if recorded, else "recover"."""
    t, meta = load(path)
    Scorer(spec, None, frame)  # report a null world_origin before any other problem
    # Logs without config events (e.g. simulated) are only accepted in the scenario frame, at axle centres.
    rig = Rig.build(spec, None if frame == "scenario" and not meta["configs"] else meta["configs"])
    cols = [k for k in NEEDED if k in t.column_names]
    if len([k for k in cols if ".placement." in k]) < 6:
        raise ScoringError(f"{path}: no tractor and trailer poses")
    rules = rules or (meta.get("attempt") or {}).get("rules") or "recover"
    return score_rows(t.select(cols).to_pylist(), spec, rig, frame, rules)
