"""Live top-down map of a (virtual) scenario next to ATS: yard, box lines, cones, obstacles, the set-up (handoff)
pose, the rig as it moves, the trailer's path, the planned route to the set-up, checkpoints and penalties. Obstacles
are the spec's `obstacles` plus the game's `obstacles_world` (ats_map.scenario, deploy.auto), coloured by kind
(building, cone, fence, trailer, pole, prop; legend with counts); the slot (box) is shaded and named.
Read-only: it never sends input.

The route comes from the JSON file the deploy runners publish (deploy.route_drive.ROUTE_FILE, env CDL_ROUTE_FILE):
forward legs solid blue, reverse legs dashed orange, faded once the route is finished or abandoned. A file for
another scenario or world_origin is ignored.

    uv run python -m ats_bridge.livemap --scenario scenarios/<virtual>.yaml [--rules recover] [--no-top]
    uv run python -m ats_bridge.livemap --scenario <yaml> --png out.png      headless snapshot (no window)

Drawn: the TARGET slot (the box: filled, red outline, labelled), the other slots ats_map found nearby (faint, with
their index), the set-up (handoff) pose as a dashed green ghost rig, obstacles by kind, the planned route, the rig.

The plugin serves one telemetry client, so this starts ats_bridge.hub (if it is not running) and reads through
it; the autopilot then shares the stream. Keys in the window: r = new attempt (reset the scorer), q = quit.
The scoring shown is for display; the runner's own scorer (deploy.*) is the record.
"""
import argparse
import collections
import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from .client import stream
from .geometry import local_to_world, wrap
from .hub import running as hub_running
from .recorder import flatten
from .scorer import Rig, Scorer, ScoringError, box_lines, load_scenario, scenario_obstacles, to_local

ROOT = Path(__file__).resolve().parents[1]
TRAIL = 1500  # trailer-rear points kept (~25 s at 60 Hz, decimated below)
ROUTE_FILE = Path(os.environ.get("CDL_ROUTE_FILE", ROOT / "data/deploy/live_route.json"))
FWD, REV = "#2e86de", "#e67e22"


def load_route(path, spec):
    """The published route if it is for this scenario and world_origin, else None. Never raises."""
    try:
        m = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
    o = spec.get("world_origin") or {}
    want = [o.get("x"), o.get("z"), o.get("yaw")]
    got = m.get("world_origin") or []
    if m.get("scenario") != spec.get("name") or len(got) != 3 or None in got or None in want or \
            any(abs(float(a) - float(b)) > 1e-3 for a, b in zip(got, want)):
        return None
    return m


def route_runs(path):
    """[[x, z, dir], ...] -> [(dir, xs, zs)] runs of constant direction (each run starts at the previous cusp)."""
    runs = []
    for i, (x, z, d) in enumerate(path):
        if not runs or runs[-1][0] != d:
            prev = path[i - 1] if i else None
            runs.append((d, [] if prev is None else [prev[0]], [] if prev is None else [prev[1]]))
        runs[-1][1].append(x)
        runs[-1][2].append(z)
    return runs


class State:
    """Filled by the reader thread, drawn by the UI thread."""

    def __init__(self, spec, rules):
        self.spec, self.rules = spec, rules
        self.lock = threading.Lock()
        self.configs, self.row = {}, None
        self.rig = self.scorer = None
        self.events = collections.deque(maxlen=8)
        self.trail = collections.deque(maxlen=TRAIL)
        self.status = "waiting for telemetry"
        self.reset_wanted = False
        self.rescue_t = None

    def new_attempt(self):
        if self.rig is not None:
            self.scorer = Scorer(self.spec, self.rig, frame="world", rules=self.rules)
        self.trail.clear()
        self.events.clear()
        self.rescue_t = None

    def feed(self, m):
        with self.lock:
            if m["t"] == "config":
                self.configs[m["id"]] = m["attrs"]
                if m["id"] in ("truck", "trailer.0"):
                    try:
                        self.rig = Rig.build(self.spec, self.configs)
                        self.status = "ok"
                    except ScoringError as e:
                        self.rig, self.scorer, self.status = None, None, str(e)
                    self.new_attempt()
                return
            if m["t"] != "frame":
                return
            row = flatten(m)
            self.row = row
            if self.reset_wanted:
                self.reset_wanted = False
                self.new_attempt()
            sc = self.scorer
            if sc is None:
                return
            for e in sc.feed(row):
                self.events.append(e)
                if e["kind"] == "rescue":
                    self.rescue_t = time.monotonic()
            # the runner drives back after a rescue; resume the display scorer once that has had time to start
            if sc.status == "failed" and self.rescue_t and time.monotonic() - self.rescue_t > 5.0:
                sc.resume()
                self.rescue_t = None
            if not row.get("paused") and row.get("trailer.connected"):
                b = sc._bodies(row)
                if b is not None and (not self.trail or math.dist(self.trail[-1], b[1].point(0, b[1].rear)) > 0.1):
                    self.trail.append(b[1].point(0, b[1].rear))


def reader(state: State):
    while True:
        for m in stream():
            state.feed(m)
        with state.lock:
            state.status = "telemetry closed (ATS quit?); reconnecting"
        time.sleep(1.0)


def ensure_hub():
    if hub_running():
        return None
    p = subprocess.Popen([sys.executable, "-m", "ats_bridge.hub"], cwd=ROOT, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True)  # outlives the map: drivers may use it
    for _ in range(30):
        if hub_running():
            break
        time.sleep(0.1)
    return p


def obstacle_patches(spec):
    """[(kind, matplotlib patch)] for every obstacle of the spec in the scenario frame: `obstacles` plus the game's
    `obstacles_world` (ats_map.scenario / deploy.auto), coloured by kind (ats_map.kinds)."""
    from matplotlib.patches import Circle
    from matplotlib.patches import Polygon as Poly

    from ats_map.kinds import COLORS, kind_of
    out = []
    for ob in scenario_obstacles(spec):
        kind = kind_of(ob)
        kw = {"fc": COLORS[kind], "ec": "k", "lw": 0.4, "alpha": 0.8, "zorder": 3}
        cx, cz = ob["center"]
        if ob.get("type", "rect") == "circle":
            out.append((kind, Circle((cx, cz), max(ob["radius"], 0.25), **kw)))
        else:
            hl, hw, yaw = ob["half_length"], ob["half_width"], ob.get("yaw", 0.0)
            pts = [local_to_world(cx, cz, yaw, sx * hw, sz * hl) for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            out.append((kind, Poly(pts, closed=True, **kw)))
    return out


def draw_obstacles(ax, spec):
    """Obstacles by kind plus a legend with counts (clipped to the view by matplotlib)."""
    from matplotlib.patches import Patch

    from ats_map.kinds import COLORS, KINDS
    counts = collections.Counter()
    for kind, patch in obstacle_patches(spec):
        ax.add_patch(patch)
        counts[kind] += 1
    if counts:
        ax.legend(handles=[Patch(fc=COLORS[k], ec="k", lw=0.4, label=f"{k} {counts[k]}") for k in KINDS if counts[k]],
                  loc="lower left", fontsize=6.5, framealpha=0.7, handlelength=1.0, borderpad=0.3)
    return counts


def other_slots(spec):
    """[(index, kind, corners)] of the other slots ats_map found near the truck (map_source.candidate_slots), in the
    scenario frame; the chosen one is left out. Older scenarios without slot sizes use 18 x 3.7 m."""
    ms = spec.get("map_source") or {}
    o = spec.get("world_origin") or {}
    if None in (o.get("x"), o.get("z"), o.get("yaw")):
        return []
    chosen = (ms.get("slot") or {}).get("index")
    out = []
    for c in ms.get("candidate_slots") or []:
        if c.get("index") == chosen:
            continue
        L, W, yaw = c.get("length", 18.0), c.get("width", 3.7), c["parked_yaw"]
        cx, cz = to_local(o["x"], o["z"], o["yaw"], *c["center"])
        cyaw = wrap(yaw - o["yaw"])
        pts = [local_to_world(cx, cz, cyaw, sx * W / 2, sz * L / 2) for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        out.append((c["index"], c.get("kind", "slot"), pts))
    return out


def draw_slots(ax, spec):
    """The target slot (the box) bold: filled, outlined, labelled "TARGET <kind>"; other ats_map slots faint with
    their index."""
    from matplotlib.patches import Polygon as Poly
    b = spec["box"]
    w, D = b["width"], b["depth"]
    for i, _kind, pts in other_slots(spec):
        ax.add_patch(Poly(pts, closed=True, fc="#bdc3c7", ec="#95a5a6", lw=0.6, ls="--", alpha=0.35, zorder=1))
        cx, cz = sum(p[0] for p in pts) / 4, sum(p[1] for p in pts) / 4
        ax.text(cx, cz, str(i), color="#7f8c8d", fontsize=7, ha="center", va="center", alpha=0.9, zorder=1,
                clip_on=True)
    slot = [local_to_world(*b["opening_center"], b["into_yaw"], u, -d) for u, d in
            ((-w / 2, 0), (w / 2, 0), (w / 2, D), (-w / 2, D))]
    ax.add_patch(Poly(slot, closed=True, fc="#f1c40f", ec="#c0392b", lw=2.2, alpha=0.45, zorder=2))
    tx, tz = local_to_world(*b["opening_center"], b["into_yaw"], 0, -D / 2)
    ms = spec.get("map_source") or {}
    sl = ms.get("slot") or {}
    label = "TARGET" + (f" #{sl['index']} {sl.get('kind', '')}" if sl.get("index") is not None else "")
    ax.text(tx, tz, label, color="#922b21", fontsize=8, fontweight="bold", ha="center", va="center",
            rotation=(math.degrees(-b["into_yaw"]) + 90 + 90) % 180 - 90, zorder=6)


def ghost_rects(spec):
    """Tractor and trailer outlines (corner lists, scenario frame) at the spec's start = the set-up (handoff) pose."""
    st = spec["start"]
    t, r = spec["rig"]["tractor"], spec["rig"]["trailer"]
    x, z = st["tractor_rear_axle"]
    yaw, y2 = st["tractor_yaw"], st["tractor_yaw"] + st.get("hitch", 0.0)
    # body-local: +x right, +z backward (as local_to_world); rear axle at the origin, hitch hitch_offset ahead
    trac = [local_to_world(x, z, yaw, sx * t["width"] / 2, sz) for sx, sz in
            ((-1, -(t["L1"] + t["front_overhang"])), (1, -(t["L1"] + t["front_overhang"])), (1, t["rear_overhang"]),
             (-1, t["rear_overhang"]))]
    hx, hz = local_to_world(x, z, yaw, 0.0, -t["hitch_offset"])
    trl = [local_to_world(hx, hz, y2, sx * r["width"] / 2, sz) for sx, sz in
           ((-1, -r["front_overhang"]), (1, -r["front_overhang"]), (1, r["L2"] + r["rear_overhang"]),
            (-1, r["L2"] + r["rear_overhang"]))]
    return trac, trl


def draw_ghost(ax, spec):
    """The set-up pose as a ghost rig (dashed outline) with an arrow and a label."""
    from matplotlib.patches import Polygon as Poly
    trac, trl = ghost_rects(spec)
    for pts in (trl, trac):
        ax.add_patch(Poly(pts, closed=True, fill=False, ec="#27ae60", lw=1.3, ls="--", alpha=0.9, zorder=4))
    st = spec["start"]
    sx, sz = st["tractor_rear_axle"]
    ex, ez = local_to_world(sx, sz, st["tractor_yaw"], 0, -9.0)
    ax.annotate("", (ex, ez), (sx, sz), arrowprops={"arrowstyle": "->", "color": "#27ae60", "lw": 1.5}, zorder=4)
    ax.text(ex, ez, " set-up", color="#1e8449", fontsize=8, va="center", zorder=4)


def draw_static(ax, spec):
    from matplotlib.patches import Circle
    poly = spec["yard"]["polygon"]
    xs, zs = zip(*(poly + poly[:1]))
    ax.plot(xs, zs, color="#888", lw=1.5, ls="--")
    for _, a, c in box_lines(spec):
        ax.plot([a[0], c[0]], [a[1], c[1]], color="#d4a017", lw=3, solid_capstyle="butt")
    r = spec["cones"]["radius"]
    for cx, cz in spec["cones"]["positions"]:
        ax.add_patch(Circle((cx, cz), max(r, 0.35), color="#ff7a00", zorder=3))
    draw_obstacles(ax, spec)
    draw_slots(ax, spec)
    draw_ghost(ax, spec)
    pad = 3
    ax.set_xlim(min(p[0] for p in poly) - pad, max(p[0] for p in poly) + pad)
    ax.set_ylim(min(p[1] for p in poly) - pad, max(p[1] for p in poly) + pad)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


def draw_route_static(ax, m):
    """A published route message (load_route) on ax: forward solid blue, reverse dashed orange."""
    if not m:
        return
    for d, xs, zs in route_runs(m.get("path") or []):
        ax.plot(xs, zs, color=FWD if d > 0 else REV, lw=1.8, ls="-" if d > 0 else "--", zorder=2)


def render_png(spec, out, route=None, bodies=None, truck=None, title=None, extent=None):
    """Headless picture of what the live window shows (slot, other slots, obstacles, set-up ghost, route, rig).
    bodies: scorer bodies (tractor, trailer) or None; truck: (x, z, yaw) scenario frame for an arrow when no bodies;
    extent: extra points to keep in view."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    draw_static(ax, spec)
    draw_route_static(ax, route)
    pts = [tuple(p) for p in extent or []]
    if bodies is not None:
        tr, tl = bodies
        ax.add_patch(Polygon(tl.corners(), closed=True, fc="#dddddd", ec="k", lw=0.8, zorder=5))
        ax.add_patch(Polygon(tr.corners(), closed=True, fc="#4a90d9", ec="k", lw=0.8, zorder=5))
        pts += list(tr.corners()) + list(tl.corners())
    elif truck is not None:
        x, z, yaw = truck[:3]
        ex, ez = local_to_world(x, z, yaw, 0, -5.0)
        ax.annotate("", (ex, ez), (x, z), arrowprops={"arrowstyle": "-|>", "color": "#c0392b", "lw": 2.2}, zorder=6)
        ax.text(x, z, "  truck", color="#c0392b", fontsize=8, zorder=6)
        pts.append((x, z))
    if pts:
        x0, x1 = ax.get_xlim()
        z0, z1 = ax.get_ylim()
        ax.set_xlim(min([x0] + [p[0] - 4 for p in pts]), max([x1] + [p[0] + 4 for p in pts]))
        ax.set_ylim(min([z0] + [p[1] - 4 for p in pts]), max([z1] + [p[1] + 4 for p in pts]))
    ax.set_title(title or f"CDL live map: {spec['name']}", fontsize=8)
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return Path(out)


def snapshot(spec, out, rules="recover", timeout=5.0):
    """render_png with the published route and the rig from telemetry (read-only; no rig if none arrives)."""
    state = State(spec, rules)
    bodies, t0 = None, time.monotonic()
    try:
        gen = stream(retry=False)
        for m in gen:
            state.feed(m)
            if state.scorer is not None and state.row is not None:
                bodies = state.scorer._bodies(state.row)
                if bodies is not None:
                    break
            if time.monotonic() - t0 > timeout:
                break
        gen.close()
    except OSError:
        pass
    return render_png(spec, out, load_route(ROUTE_FILE, spec), bodies)


def describe(e):
    k = e["kind"]
    if k == "checkpoint":
        return f"{e['t']:5.1f}s  {e.get('id', '')} reached"
    if k == "penalty":
        return f"{e['t']:5.1f}s  +{e['points']:g} {e['reason']} {e.get('detail') or ''}"
    if k == "rescue":
        return f"{e['t']:5.1f}s  RESCUE ({e['reason']}) -> {e['to']}"
    return f"{e.get('t', 0):5.1f}s  {k} {e.get('reason', '')} {e.get('detail') or ''}"


def run_ui(state: State, top=True):
    import matplotlib
    matplotlib.use("TkAgg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon

    plt.rcParams["toolbar"] = "None"
    fig, ax = plt.subplots(figsize=(5.2, 5.6))
    tag = f" [fake game {os.environ['CDL_PORT_BASE']}]" if os.environ.get("CDL_PORT_BASE") else ""
    fig.canvas.manager.set_window_title(f"CDL live map{tag}: {state.spec['name']}")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.83, bottom=0.02)
    draw_static(ax, state.spec)
    tractor = Polygon([[0, 0]] * 4, closed=True, fc="#4a90d9", ec="k", lw=0.8, zorder=5)
    trailer = Polygon([[0, 0]] * 4, closed=True, fc="#dddddd", ec="k", lw=0.8, zorder=4)
    ax.add_patch(trailer)
    ax.add_patch(tractor)
    (trail,) = ax.plot([], [], color="#c0392b", lw=1, alpha=0.6, zorder=2)
    hud = fig.text(0.02, 0.985, "", va="top", family="monospace", fontsize=8.5)
    log = fig.text(0.98, 0.985, "", va="top", ha="right", family="monospace", fontsize=7.5, color="#444")
    if top:
        try:
            w = fig.canvas.manager.window
            w.attributes("-topmost", True)
            w.geometry(os.environ.get("CDL_MAP_GEOMETRY", "+20+40"))  # Tk WxH+X+Y, e.g. to place two maps
        except Exception as e:  # noqa: BLE001 - window-manager niceties only
            print(f"livemap: could not keep the window on top ({e})")

    def on_key(ev):
        if ev.key == "r":
            with state.lock:
                state.reset_wanted = True
        elif ev.key == "q":
            plt.close(fig)
    fig.canvas.mpl_connect("key_press_event", on_key)

    origin = tuple(state.spec["world_origin"][k] for k in ("x", "z", "yaw"))
    route_art, route_seen, route_poll = [], None, 0.0

    def draw_route(m):
        for a in route_art:
            a.remove()
        route_art.clear()
        if m is None:
            return
        alpha = 0.9 if m.get("active") else 0.25
        for d, xs, zs in route_runs(m.get("path") or []):
            (ln,) = ax.plot(xs, zs, color=FWD if d > 0 else REV, lw=1.6, ls="-" if d > 0 else "--", alpha=alpha,
                            zorder=2)
            route_art.append(ln)
        h = m.get("handoff")
        if h and m.get("active"):
            hx, hz = local_to_world(h[0], h[1], h[2], 0, -3.0)
            route_art.append(ax.annotate("", (hx, hz), (h[0], h[1]), zorder=6,
                                         arrowprops={"arrowstyle": "-|>", "color": "#27ae60", "lw": 2}))
            (pt,) = ax.plot([h[0]], [h[1]], "o", color="#27ae60", ms=5, zorder=6)
            route_art.append(pt)

    while plt.fignum_exists(fig.number):
        now = time.monotonic()
        if now - route_poll > 0.5:
            route_poll = now
            try:
                mt = ROUTE_FILE.stat().st_mtime
            except OSError:
                mt = None
            if mt != route_seen:
                route_seen = mt
                draw_route(load_route(ROUTE_FILE, state.spec) if mt else None)
        with state.lock:
            row, sc, status = state.row, state.scorer, state.status
            events, pts = list(state.events), list(state.trail)[::3]
            bodies = sc._bodies(row) if (sc is not None and row is not None) else None
        lines = []
        if bodies is not None:
            tr, tl = bodies
            tractor.set_xy(tr.corners())
            trailer.set_xy(tl.corners())
            hitch = math.degrees(wrap(tl.yaw - tr.yaw))
            lat, depth = sc.in_box(*tl.point(0, tl.rear))
            v = row.get("truck.speed") or 0.0
            gear = row.get("truck.displayed.gear", row.get("truck.engine.gear"))
            gear = {None: "?", 0: "N"}.get(gear, "R" if (gear or 0) < 0 else "D")
            passed = sc.ids[sc.passed] if sc.passed >= 0 else "-"
            s = sc.score()
            lines += [f"time {sc.t:5.1f}s   last checkpoint {passed}   status {sc.outcome or sc.status}",
                      f"gear {gear}  speed {v:+.2f} m/s  hitch {hitch:+5.1f} deg"
                      + ("  JACKKNIFE" if abs(hitch) > 60 else ""),
                      (f"pull-ups {sc.pull_ups}  encroach {sc.encroachments}  rescues {sc.rescues}  "
                       f"points {s['total']:.2f}"),
                      f"trailer rear: {lat:+.2f} m off centre, {depth:5.1f} m deep"]
        elif row is not None and not row.get("trailer.connected"):
            lines.append("no trailer attached")
        else:
            lines.append(status)
        if row is not None and row.get("paused"):
            lines.append("PAUSED")
        if bodies is None and row is not None and status == "ok":
            x, z = row.get("truck.world.placement.x"), row.get("truck.world.placement.z")
            if x is not None:
                lx, lz = to_local(*origin, x, z)
                lines.append(f"truck at {lx:.0f}, {lz:.0f} m in the scenario frame")
        hud.set_text("\n".join(lines))
        log.set_text("\n".join(describe(e) for e in events[-6:]))
        if pts:
            trail.set_data(*zip(*pts))
        else:
            trail.set_data([], [])
        fig.canvas.draw_idle()
        plt.pause(1 / 15)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m ats_bridge.livemap", description=__doc__.split("\n\n")[0])
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--rules", default="recover", choices=["recover", "terminate"])
    ap.add_argument("--no-top", action="store_true", help="do not keep the window above other windows")
    ap.add_argument("--png", help="headless: write what the window shows (with the rig from one telemetry frame "
                                  "and the published route) to this PNG and exit")
    a = ap.parse_args(argv)
    spec = load_scenario(a.scenario)
    if not spec.get("world_origin") or None in spec["world_origin"].values():
        ap.error(f"{a.scenario} has no world_origin; anchor one first: python -m deploy.virtual anchor")
    if a.png:
        print(snapshot(spec, a.png, a.rules))
        return 0
    ensure_hub()
    state = State(spec, a.rules)
    threading.Thread(target=reader, args=(state,), daemon=True).start()
    run_ui(state, top=not a.no_top)
    return 0


if __name__ == "__main__":
    sys.exit(main())
