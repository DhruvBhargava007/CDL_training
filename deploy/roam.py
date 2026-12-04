"""Roaming map: drive around, see every slot near the truck with a feasibility colour, lock one, dock there.

    uv run --no-sync python -m deploy.roam [--lesson training_course]          # read-only roaming map
    uv run --no-sync python -m deploy.auto --roam                              # the same
    uv run --no-sync python -m deploy.roam --run expert --yard-confirmed       # Enter in the map = lock + dock
    uv run --no-sync python -m deploy.roam --target nearest --run coach --yard-confirmed -- --human sim
    uv run --no-sync python -m deploy.roam --headless --frames data/deploy/roam  # no window: PNG frames

Telemetry is read-only (through ats_bridge.hub, started if needed, so a runner can share the stream). The map is
in WORLD coordinates (north up) and follows the truck. A background thread re-runs the ats_map pickup when the
truck is more than --move m (25) from the last query centre and at least --min-interval s (3) after the last
query; the UI and the telemetry reader never wait for it. Sector reads are cached in the Extractor, so a repeat
query only parses newly reached sectors (~0.1-0.5 s).

Every slot found within --radius (120 m) is drawn with its index and a feasibility colour (cheap checks only):
  green  fits the expert's slot-shape range and has a clear set-up pose in this yard (deploy.auto.clear_setups:
         the cached box-frame sweep library, lofisim.sweeps, filtered by the slot's yard and the game obstacles)
  amber  shape fits, but no clear set-up pose (tight yard, obstacles in the sweep, no collision-free set-up pose,
         an obstacle inside the slot)
  grey   outside the expert's range (slot size, mirrored side, rig)
The nearest green slot is the suggested TARGET, with its distance and bearing from the truck. Obstacles are drawn by
kind (ats_map.kinds). Route planning only happens for a locked target.

Selecting (map window keys; the same as lines typed in this terminal):
  n / p      next / previous slot (by distance)        Enter / l   lock the selected slot (or the suggestion)
  Esc / u    unlock (stops a running runner with Ctrl-C) r           re-query now          q   quit
  a number   select that slot index
Locking runs deploy.auto for that slot in a subprocess (same extraction centre, so the index means the same slot):
it writes the scenario, checks it and plans the route from the current pose; the map then shows the set-up pose
(ghost rig) and the planned route. With --run expert|coach --yard-confirmed the runner starts on that target exactly
as `deploy.auto --run`; when it exits the map unlocks and roams again. Nothing moves without --yard-confirmed.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
COLORS = {"green": "#27ae60", "fit": "#a9dfbf", "amber": "#f39c12", "grey": "#95a5a6"}


# ---- geometry helpers -------------------------------------------------------------------------------------------
def fwd(yaw):
    return (-math.sin(yaw), -math.cos(yaw))


def distance_bearing(pose, point):
    """(m, deg) of a world point from the truck: bearing 0 = straight ahead, + = to the right."""
    dx, dz = point[0] - pose["x"], point[1] - pose["z"]
    f = fwd(pose.get("yaw") or 0.0)
    r = (math.cos(pose.get("yaw") or 0.0), -math.sin(pose.get("yaw") or 0.0))
    return math.hypot(dx, dz), math.degrees(math.atan2(dx * r[0] + dz * r[1], dx * f[0] + dz * f[1]))


def bearing_text(deg):
    if abs(deg) < 10:
        return "ahead"
    if abs(deg) > 170:
        return "behind"
    return f"{abs(deg):.0f} deg {'right' if deg > 0 else 'left'}"


# ---- one query: slots + obstacles + feasibility ------------------------------------------------------------------
@dataclass
class SlotView:
    index: int
    kind: str
    centre: tuple
    polygon: list
    size: tuple          # (width, length) m
    status: str          # green | amber | grey
    reasons: list = field(default_factory=list)
    n_clear: int = 0
    opening: tuple | None = None
    yard: list | None = None  # world polygon of the slot's yard (the drivable region: lot + roads)


@dataclass
class QueryResult:
    centre: tuple
    t: float
    seconds: float
    map_name: str
    slots: list
    obstacles: list      # world-frame obstacle dicts with kind
    notes: list = field(default_factory=list)


class Assessor:
    """ats_map pickup around a point plus cheap per-slot feasibility (no route planning)."""

    def __init__(self, a, expert, show=print):
        from ats_map.extract import Extractor
        from ats_map.hashfs import FileSystem, default_game_dir
        from ats_map.scenario import game_version
        from ats_map.scenes import find_lesson, lesson_title, map_name_of
        game_dir = a.game_dir or default_game_dir()
        if game_dir is None:
            raise SystemExit("ATS install not found: pass --game-dir or set CDL_ATS_DIR")
        self.fs = FileSystem.from_game_dir(game_dir)
        self.lesson_label, self.map_name = None, a.map
        if a.lesson:
            les = find_lesson(self.fs, a.lesson)
            self.lesson_label = f"{les.unit} ({lesson_title(self.fs, les)})"
            self.map_name = self.map_name or map_name_of(les.map_path)
        self.map_name = self.map_name or "usa"
        self.ex = Extractor(self.fs)
        self.version = game_version(self.fs)
        self.base = yaml.safe_load(Path(a.base).read_text())
        self.a, self.expert, self.show = a, expert, show
        from lofisim.sweeps import observes_layout
        self.per_layout = observes_layout(str(expert))

    def __call__(self, x, z):
        from ats_map.scenario import build_spec, slot_box

        from .auto import clear_setups, obstacles_in_box, shape_check, slot_drivable, soft_kinds
        t0 = time.monotonic()
        a = self.a
        ex = self.ex.extract(x, z, a.radius, self.map_name, a.lesson)
        ex.drivable = None
        if not a.lot_only and not a.lesson:  # academy lessons keep the course yard (see deploy.auto.pickup)
            from ats_map.drivable import DrivableMap
            ex.drivable = DrivableMap(self.ex._maps[self.map_name], self.ex.defs, ex.areas, x, z, a.radius,
                                      must=[s.polygon or s.corners() for s in ex.slots])
            from .auto import add_medians
            add_medians(ex)
        order = sorted(range(len(ex.slots)), key=lambda i: math.hypot(ex.slots[i].center[0] - x,
                                                                       ex.slots[i].center[1] - z))
        views = []
        for i in order[:a.max_slots]:
            s = ex.slots[i]
            spec, msgs = build_spec(self.base, ex, i, "roam", "roam", self.version, self.lesson_label,
                                    drivable=slot_drivable(ex, i, {"x": x, "z": z}), soft=soft_kinds(a))
            _, shape = shape_check(spec, self.expert)
            why, status, n = list(shape), "grey", 0
            if not shape:
                status = "amber"
                if any(m.startswith("no collision-free start") for m in msgs):
                    why.append("no collision-free set-up pose")
                if obstacles_in_box(spec):
                    why.append("obstacle inside the slot")
                need = getattr(a, "min_pullup_room", None)
                if self.per_layout and need is not None:
                    from lofisim.multi import pullup_room
                    room = pullup_room(spec)
                    if room < need:
                        why.append(f"no room to pull up at the slot ({room:.1f} m < {need:g} m)")
                if not why:
                    # a slot-shape expert sees the yard and obstacles: one sweep library per layout (~30 s to
                    # build), so roaming only uses cached ones and leaves the rest to the lock (status "fit")
                    n, reason = clear_setups(spec, self.expert, a, lambda m: None, build_missing=not self.per_layout)
                    if n:
                        status = "green"
                    elif n is None:
                        status = "fit"
                        why.append(reason)
                    else:
                        why.append(reason)
            end = spec["map_source"]["slot"]["opening_end"]
            views.append(SlotView(i, s.kind, tuple(s.center), [tuple(p) for p in (s.polygon or s.corners())],
                                  (s.width, s.length), status, why, n, tuple(slot_box(s, end)[0]),
                                  spec["map_source"]["yard_world"]))
        obstacles = [o.schema() for o in ex.obstacles]
        return QueryResult((x, z), time.time(), time.monotonic() - t0, self.map_name, views, obstacles, ex.notes[:5])


# ---- refresh / selection logic (no UI, testable) -------------------------------------------------------------
class Roamer:
    """Decides when to re-query (moved > move m from the last centre, >= min_interval s since the last query, none
    running), runs queries on one background thread, and keeps the slot selection / lock."""

    def __init__(self, query, move=25.0, min_interval=3.0, clock=time.monotonic, executor=None):
        self.query, self.move, self.min_interval, self.clock = query, move, min_interval, clock
        self.pool = executor or ThreadPoolExecutor(1, thread_name_prefix="roam-query")
        self.lock = threading.Lock()
        self.result: QueryResult | None = None
        self.future = None
        self.last_centre = None
        self.last_start = -math.inf
        self.queries = 0
        self.error = None
        self.force = False
        self.cursor = None        # selected slot index (None: follow the suggestion)
        self.locked = None        # locked slot index
        self.locked_centre = None

    @property
    def busy(self):
        return self.future is not None and not self.future.done()

    def due(self, pose, now=None):
        now = self.clock() if now is None else now
        if self.busy or now - self.last_start < self.min_interval:
            return False
        if self.force or self.last_centre is None:
            return True
        return math.dist(self.last_centre, (pose["x"], pose["z"])) > self.move

    def update(self, pose, now=None):
        """Call often (UI tick): starts a background query when due. Returns True if one was started."""
        self._collect()
        if pose is None or self.locked is not None or not self.due(pose, now):
            return False
        now = self.clock() if now is None else now
        self.last_start, self.last_centre, self.force = now, (pose["x"], pose["z"]), False
        self.queries += 1
        self.future = self.pool.submit(self.query, pose["x"], pose["z"])
        return True

    def _collect(self):
        f = self.future
        if f is not None and f.done():
            self.future = None
            try:
                r = f.result()
            except Exception as e:  # noqa: BLE001 - shown in the HUD, roaming continues
                self.error = f"query failed: {e}"
                return
            with self.lock:
                self.result, self.error = r, None
                if self.cursor is not None and self.cursor not in {s.index for s in r.slots}:
                    self.cursor = None

    def wait(self, timeout=30.0):
        f = self.future
        if f is not None:
            f.result(timeout)
        self._collect()

    # selection
    def slots_by_distance(self, pose):
        r = self.result
        if r is None:
            return []
        return sorted(r.slots, key=lambda s: math.hypot(s.centre[0] - pose["x"], s.centre[1] - pose["z"]))

    def suggestion(self, pose):
        """Nearest green slot, else the nearest "fit" one (shape fits, set-up not checked yet), or None."""
        order = self.slots_by_distance(pose)
        return next((s for s in order if s.status == "green"), None) or \
            next((s for s in order if s.status == "fit"), None)

    def slot(self, index):
        r = self.result
        return next((s for s in r.slots if s.index == index), None) if r else None

    def selected(self, pose):
        if self.locked is not None:
            return self.slot(self.locked)
        if self.cursor is not None:
            return self.slot(self.cursor)
        return self.suggestion(pose)

    def step(self, pose, k):
        order = self.slots_by_distance(pose)
        if not order or self.locked is not None:
            return None
        cur = self.selected(pose)
        idx = [s.index for s in order]
        j = idx.index(cur.index) if cur is not None and cur.index in idx else (-1 if k > 0 else 0)
        self.cursor = idx[(j + k) % len(idx)]
        return self.cursor

    def select(self, index):
        if self.locked is None and self.slot(index) is not None:
            self.cursor = index
        return self.cursor

    def do_lock(self, pose):
        s = self.selected(pose)
        if s is None or self.locked is not None or self.result is None:
            return None
        self.locked, self.locked_centre = s.index, self.result.centre
        return s

    def unlock(self):
        self.locked = self.locked_centre = None
        self.force = True


# ---- locked target: deploy.auto in a subprocess -------------------------------------------------------------------
class Target:
    """deploy.auto for one slot (scenario, checks, route; optionally the runner), output collected for the HUD."""

    def __init__(self, slot, centre, a, extra, on_exit=None):
        stamp = time.strftime("%Y%m%d_%H%M%S")
        base = yaml.safe_load(Path(a.base).read_text())["name"]
        self.scenario = ROOT / "scenarios" / f"{base}_auto_{stamp}_slot{slot.index}.yaml"
        self.record = ROOT / "data/deploy/auto" / f"{self.scenario.stem}.json"
        self.slot, self.lines = slot, collections.deque(maxlen=6)
        argv = [sys.executable, "-m", "deploy.auto", "--slot", str(slot.index), "--centre",
                f"{centre[0]},{centre[1]}", "--radius", str(a.radius), "--no-map", "--out", str(self.scenario),
                "--base", str(a.base)]
        for k in ("map", "lesson", "expert", "game_dir"):
            v = getattr(a, k, None)
            if v:
                argv += [f"--{k.replace('_', '-')}", str(v)]
        if getattr(a, "lot_only", False):
            argv += ["--lot-only"]
        if getattr(a, "hard_cones", False):
            argv += ["--hard-cones"]
        argv += ["--yard-tol", str(getattr(a, "yard_tol", 1.0))]
        if a.run:
            argv += ["--run", a.run, "--yard-confirmed"]
        if extra:
            argv += ["--", *extra]
        self.argv = argv
        self.proc = subprocess.Popen(argv, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                     env={**os.environ, "PYTHONUNBUFFERED": "1"})
        self.on_exit = on_exit
        self.spec = self.plan = None
        self.code = None
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            line = line.rstrip()
            if line and "Warning" not in line and "warnings.warn" not in line:
                self.lines.append(line)
                print(f"  [target {self.slot.index}] {line}", flush=True)
            if self.scenario.exists() and ("plan picture:" in line or "REFUSED" in line or "run:" in line):
                self.load()
        self.code = self.proc.wait()
        self.load()
        if self.on_exit:
            self.on_exit(self)

    def load(self):
        try:
            self.spec = yaml.safe_load(self.scenario.read_text())
        except (OSError, yaml.YAMLError):
            self.spec = None
        try:
            rec = json.loads(self.record.read_text())
            self.plan = (rec.get("steps") or {}).get("setup") or {}
            if rec.get("refused"):
                self.plan["refused"] = rec["refused"]
        except (OSError, ValueError):
            pass

    @property
    def running(self):
        return self.code is None

    def stop(self):
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGINT)  # the runners brake, park and disarm on Ctrl-C


# ---- telemetry (read-only) ------------------------------------------------------------------------------------------
class PoseReader:
    def __init__(self):
        self.pose, self.status, self.lock = None, "waiting for telemetry", threading.Lock()

    def run(self):
        from ats_bridge.client import stream
        from ats_bridge.recorder import flatten

        from .ats_driver import truck_state
        while True:
            configs = {}
            try:
                for m in stream():
                    if m.get("t") == "config":
                        configs[m["id"]] = m.get("attrs") or {}
                    elif m.get("t") == "frame":
                        st = truck_state(flatten(m), configs)
                        if st is not None:
                            with self.lock:
                                self.pose = {"x": st.x, "z": st.z, "yaw": st.yaw, "hitch": st.hitch,
                                             "v": st.v, "paused": st.paused}
                                self.status = "ok"
            except OSError as e:
                self.status = f"telemetry: {e}"
            time.sleep(1.0)


# ---- drawing (world frame, north up) --------------------------------------------------------------------------------
def rig_outline(pose, rig):
    """(tractor corners, trailer corners) in the world from the tractor rear axle pose and the hitch angle."""
    from ats_bridge.livemap import ghost_rects
    st = {"tractor_rear_axle": [pose["x"], pose["z"]], "tractor_yaw": pose["yaw"], "hitch": pose.get("hitch") or 0.0}
    return ghost_rects({"start": st, "rig": rig})


def to_world(spec, pts):
    from ats_bridge.geometry import local_to_world
    o = spec["world_origin"]
    return [local_to_world(o["x"], o["z"], o["yaw"], p[0], p[1]) for p in pts]


def draw(ax, roamer, pose, rig, target=None, view=95.0, route_file=None):
    """One frame of the roaming map on ax (cleared)."""
    from matplotlib.patches import Circle, Rectangle
    from matplotlib.patches import Polygon as Poly

    from ats_bridge.geometry import local_to_world
    from ats_map.kinds import COLORS as KC
    from ats_map.kinds import KINDS, kind_of
    ax.clear()
    r = roamer.result
    cx, cz = (pose["x"], pose["z"]) if pose else (r.centre if r else (0.0, 0.0))
    ax.set_xlim(cx - view, cx + view)
    ax.set_ylim(cz + view, cz - view)  # world z down = north up (as the ats_map preview)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    counts = collections.Counter()
    sel = roamer.selected(pose) if pose else None
    sug = roamer.suggestion(pose) if pose else None
    if r is not None:
        ax.add_patch(Circle(r.centre, roamer_radius(roamer), fill=False, ec="#bbb", lw=0.8, ls=":"))
        for o in r.obstacles:
            k = kind_of(o)
            counts[k] += 1
            kw = {"fc": KC[k], "ec": "k", "lw": 0.3, "alpha": 0.75, "zorder": 2}
            if o["type"] == "circle":
                ax.add_patch(Circle(o["center"], max(o["radius"], 0.3), **kw))
            else:
                c, hl, hw, yaw = o["center"], o["half_length"], o["half_width"], o["yaw"]
                pts = [local_to_world(c[0], c[1], yaw, sx * hw, sz * hl) for sx, sz in ((-1, -1), (1, -1), (1, 1),
                                                                                       (-1, 1))]
                ax.add_patch(Poly(pts, closed=True, **kw))
        if sel is not None and sel.yard:
            ax.add_patch(Poly(sel.yard, closed=True, fc="#d6eaf8", ec="#5dade2", lw=0.8, alpha=0.45, zorder=1))
        for s in r.slots:
            bold = sel is not None and s.index == sel.index
            ax.add_patch(Poly(s.polygon, closed=True, fc=COLORS[s.status], alpha=0.55 if bold else 0.3,
                              ec="#c0392b" if bold else COLORS[s.status], lw=2.4 if bold else 0.8, zorder=3))
            ax.text(s.centre[0], s.centre[1], str(s.index), fontsize=7, ha="center", va="center", zorder=4,
                    color="k", clip_on=True, fontweight="bold" if bold else "normal")
        if counts:
            from matplotlib.patches import Patch
            hs = [Patch(fc=COLORS[c], alpha=0.5, label=lab) for c, lab in
                  (("green", "fits, clear set-up"), ("fit", "fits, set-up checked on lock"),
                   ("amber", "shape ok, no clear set-up"), ("grey", "outside expert"))]
            hs += [Patch(fc=KC[k], ec="k", lw=0.3, label=f"{k} {counts[k]}") for k in KINDS if counts[k]]
            ax.legend(handles=hs, loc="lower left", fontsize=6, framealpha=0.75, handlelength=1.0)
    if target is not None and target.spec and target.spec.get("world_origin"):
        from ats_bridge.livemap import ghost_rects, load_route, route_runs
        for pts in ghost_rects(target.spec):
            ax.add_patch(Poly(to_world(target.spec, pts), closed=True, fill=False, ec="#27ae60", lw=1.4, ls="--",
                              zorder=5))
        rw = (target.plan or {}).get("route_world")
        live = load_route(route_file, target.spec) if route_file else None
        if live and live.get("path"):
            rw = [[*to_world(target.spec, [p[:2]])[0], p[2]] for p in live["path"]]
        for d, xs, zs in route_runs(rw or []):
            ax.plot(xs, zs, color="#2e86de" if d > 0 else "#e67e22", lw=1.8, ls="-" if d > 0 else "--", zorder=5)
    if pose is not None and rig is not None:
        trac, trl = rig_outline(pose, rig)
        ax.add_patch(Poly(trl, closed=True, fc="#dddddd", ec="k", lw=0.8, zorder=6))
        ax.add_patch(Poly(trac, closed=True, fc="#4a90d9", ec="k", lw=0.8, zorder=6))
    elif pose is not None:
        ax.add_patch(Rectangle((pose["x"] - 1.3, pose["z"] - 1.3), 2.6, 2.6, fc="#4a90d9", zorder=6))
    if pose is not None and sel is not None:  # a line to the target, and keep it in view
        tx, tz = sel.opening or sel.centre
        ax.plot([pose["x"], tx], [pose["z"], tz], color="#c0392b", lw=1.0, ls=":", zorder=5)
        ax.text(tx, tz, f" TARGET {sel.index}", color="#922b21", fontsize=8, fontweight="bold", zorder=7,
                clip_on=True)
        far = max(abs(tx - cx), abs(tz - cz)) + 12.0
        if far > view:
            ax.set_xlim(cx - far, cx + far)
            ax.set_ylim(cz + far, cz - far)
    lines = hud_lines(roamer, pose, sel, sug, target)
    ax.set_title("\n".join(lines), fontsize=7.5, loc="left", family="monospace")


def roamer_radius(roamer):
    return getattr(roamer, "radius", 120.0)


def hud_lines(roamer, pose, sel, sug, target):
    r = roamer.result
    out = []
    if pose is None:
        out.append("waiting for telemetry")
    if r is None:
        out.append("querying the map ..." if roamer.busy else (roamer.error or "no map query yet"))
    else:
        age = time.time() - r.t
        n = collections.Counter(s.status for s in r.slots)
        out.append(f"{r.map_name}: {len(r.slots)} slots ({n['green']} green, {n['fit']} fit, {n['amber']} amber, "
                   f"{n['grey']} grey), "
                   f"{len(r.obstacles)} obstacles; query {r.seconds:.1f} s, {age:.0f} s ago"
                   + ("  [updating]" if roamer.busy else ""))
    if pose is not None and sel is not None:
        d, b = distance_bearing(pose, sel.opening or sel.centre)
        tag = "LOCKED" if roamer.locked is not None else ("TARGET (suggested)" if sug is not None and
                                                          sel.index == sug.index and roamer.cursor is None
                                                          else "selected")
        out.append(f"{tag}: slot {sel.index} {sel.kind} {sel.size[0]:.1f} x {sel.size[1]:.1f} m, {sel.status}, "
                   f"{d:.0f} m {bearing_text(b)}" + (f"  ({'; '.join(sel.reasons)[:70]})" if sel.reasons else ""))
    elif r is not None:
        out.append("no slot fits the expert here: keep driving")
    if target is not None:
        if target.lines:
            out.append(f"target {target.slot.index}: {target.lines[-1][:110]}")
        if not target.running and target.code is not None:
            out.append(f"target run ended (exit {target.code}); Esc to roam" if target.code else
                       "target ready (Esc to roam)")
    out.append("keys: n/p select  Enter lock  Esc unlock  r re-query  q quit")
    return out


# ---- app ----------------------------------------------------------------------------------------------------------
class App:
    def __init__(self, a, extra, query=None, pose_source=None, show=print):
        from .auto import default_expert
        self.a, self.extra, self.show = a, extra, show
        expert = Path(a.expert) if a.expert and a.expert != "planner" else (a.expert or default_expert(show))
        a.expert = str(expert)
        self.roamer = Roamer(query or Assessor(a, expert, show), a.move, a.min_interval)
        self.roamer.radius = a.radius
        self.reader = pose_source
        self.target = None
        self.rig = yaml.safe_load(Path(a.base).read_text())["rig"]
        self.quit = False
        self.auto_lock = a.target
        from ats_bridge.livemap import ROUTE_FILE
        self.route_file = ROUTE_FILE

    def pose(self):
        return self.reader.pose if self.reader else None

    def tick(self):
        pose = self.pose()
        self.roamer.update(pose)
        if self.auto_lock and self.roamer.result is not None and pose is not None and self.target is None:
            if self.auto_lock != "nearest":
                self.roamer.select(int(self.auto_lock))
            if self.roamer.selected(pose) is not None:
                self.auto_lock = None
                self.lock()
        return pose

    def command(self, c):
        pose = self.pose()
        c = c.strip().lower()
        if c in ("n", "right", "down"):
            self.roamer.step(pose, 1)
        elif c in ("p", "left", "up"):
            self.roamer.step(pose, -1)
        elif c in ("enter", "l", "lock"):
            self.lock()
        elif c in ("escape", "u", "unlock"):
            self.unlock()
        elif c == "r":
            self.roamer.force = True
        elif c == "q":
            self.quit = True
        elif c.isdigit():
            self.roamer.select(int(c))

    def lock(self):
        pose = self.pose()
        s = self.roamer.do_lock(pose) if pose else None
        if s is None:
            return None
        self.show(f"lock: slot {s.index} ({s.kind}, {s.status}) -> deploy.auto"
                  + (f" --run {self.a.run}" if self.a.run else ""))
        self.target = Target(s, self.roamer.locked_centre, self.a, self.extra, on_exit=self._ended)
        return self.target

    def _ended(self, t):
        self.show(f"target {t.slot.index}: deploy.auto exited {t.code}")
        if self.a.run:  # an attempt (or a refusal) ended: back to roaming
            self.unlock()

    def unlock(self):
        if self.target is not None and self.target.running:
            self.target.stop()
        self.target = None
        self.roamer.unlock()

    def frame(self, out):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7.5, 8))
        draw(ax, self.roamer, self.pose(), self.rig, self.target, self.a.view, self.route_file)
        fig.savefig(out, dpi=100, bbox_inches="tight")
        plt.close(fig)
        return Path(out)

    def run_ui(self):
        import matplotlib
        matplotlib.use("TkAgg")
        import matplotlib.pyplot as plt
        plt.rcParams["toolbar"] = "None"
        fig, ax = plt.subplots(figsize=(7, 7.6))
        fig.canvas.manager.set_window_title("CDL roaming map")
        fig.canvas.mpl_connect("key_press_event", lambda ev: self.command(ev.key or ""))
        while plt.fignum_exists(fig.number) and not self.quit:
            self.tick()
            draw(ax, self.roamer, self.pose(), self.rig, self.target, self.a.view, self.route_file)
            fig.canvas.draw_idle()
            plt.pause(0.25)

    def run_headless(self, frames, every, duration):
        frames = Path(frames)
        frames.mkdir(parents=True, exist_ok=True)
        t0, k, last = time.monotonic(), 0, -math.inf
        while not self.quit and (duration is None or time.monotonic() - t0 < duration):
            self.tick()
            if time.monotonic() - last >= every:
                last = time.monotonic()
                p = self.frame(frames / f"roam_{k:04d}.png")
                pose, r = self.pose(), self.roamer.result
                sel = self.roamer.selected(pose) if pose else None
                self.show(f"frame {p.name}: truck {None if pose is None else (round(pose['x']), round(pose['z']))}"
                          f", {0 if r is None else len(r.slots)} slots, target "
                          f"{None if sel is None else (sel.index, sel.status)}"
                          + (", locked" if self.roamer.locked is not None else ""))
                k += 1
            time.sleep(0.2)


def stdin_commands(app):
    for line in sys.stdin:
        app.command(line or "")
        if app.quit:
            break


def build_parser():
    ap = argparse.ArgumentParser(prog="python -m deploy.roam", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog="Flags after -- go to deploy.expert / deploy.coach (through deploy.auto).")
    ap.add_argument("--map", default=None)
    ap.add_argument("--lesson", default=None)
    ap.add_argument("--radius", type=float, default=120.0)
    ap.add_argument("--move", type=float, default=25.0, help="m from the last query centre before a re-query")
    ap.add_argument("--min-interval", type=float, default=3.0, help="s between queries at least")
    ap.add_argument("--max-slots", type=int, default=20, help="slots assessed per query (nearest first)")
    ap.add_argument("--lot-only", action="store_true", help="yards = paved lots only (no roads)")
    ap.add_argument("--hard-cones", action="store_true", help="cones are hard obstacles (default: soft markers)")
    ap.add_argument("--yard-tol", type=float, default=1.0)
    ap.add_argument("--view", type=float, default=95.0, help="m from the truck to the window edge")
    ap.add_argument("--base", type=Path, default=ROOT / "scenarios/alley_dock_v1_vnl56.yaml")
    ap.add_argument("--game-dir", type=Path, default=None)
    ap.add_argument("--expert", default=None)
    ap.add_argument("--sweep-margin", type=float, default=0.5)
    ap.add_argument("--min-success", type=float, default=0.95)
    ap.add_argument("--rollouts", type=int, default=8)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--target", default=None, help="lock automatically: nearest (suggestion) or a slot index")
    ap.add_argument("--run", choices=("expert", "coach"), default=None)
    ap.add_argument("--yard-confirmed", action="store_true")
    ap.add_argument("--headless", action="store_true", help="no window: write PNG frames to --frames")
    ap.add_argument("--frames", type=Path, default=ROOT / "data/deploy/roam")
    ap.add_argument("--frame-every", type=float, default=5.0)
    ap.add_argument("--duration", type=float, default=None, help="headless: stop after this many s")
    ap.add_argument("--no-hub", action="store_true", help="read the telemetry plugin directly (no runner sharing)")
    ap.add_argument("--no-stdin", action="store_true", help="do not read commands from this terminal")
    return ap


def main(argv=None, show=print):
    argv = list(sys.argv[1:] if argv is None else argv)
    extra = []
    if "--" in argv:
        k = argv.index("--")
        argv, extra = argv[:k], argv[k + 1:]
    a = build_parser().parse_args(argv)
    if a.run and not a.yard_confirmed:
        show("refusing to move the truck: confirm the yard is clear with --yard-confirmed")
        return 2
    if not a.no_hub:
        from ats_bridge.livemap import ensure_hub
        ensure_hub()
    reader = PoseReader()
    threading.Thread(target=reader.run, daemon=True).start()
    app = App(a, extra, pose_source=reader, show=show)
    if not a.no_stdin and sys.stdin and sys.stdin.isatty():
        threading.Thread(target=stdin_commands, args=(app,), daemon=True).start()
    try:
        if a.headless:
            app.run_headless(a.frames, a.frame_every, a.duration)
        else:
            app.run_ui()
    except KeyboardInterrupt:
        pass
    finally:
        if app.target is not None and app.target.running:
            app.target.stop()
            try:
                app.target.proc.wait(20)
            except subprocess.TimeoutExpired:
                app.target.proc.kill()
    return 0


if __name__ == "__main__":
    sys.exit(main())
