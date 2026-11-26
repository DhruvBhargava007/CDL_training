"""Live top-down map of a (virtual) scenario next to ATS: yard, box lines, cones, start pose, the rig as it moves,
the trailer's path, checkpoints and penalties. Read-only: it never sends input.

    uv run python -m ats_bridge.livemap --scenario scenarios/<virtual>.yaml [--rules recover] [--no-top]

The plugin serves one telemetry client, so this starts ats_bridge.hub (if it is not running) and reads through
it; the autopilot then shares the stream. Keys in the window: r = new attempt (reset the scorer), q = quit.
The scoring shown is for display; the runner's own scorer (deploy.*) is the record.
"""
import argparse
import collections
import math
import subprocess
import sys
import threading
import time
from pathlib import Path

from .client import stream
from .geometry import local_to_world, wrap
from .hub import running as hub_running
from .recorder import flatten
from .scorer import Rig, Scorer, ScoringError, box_lines, load_scenario, to_local

ROOT = Path(__file__).resolve().parents[1]
TRAIL = 1500  # trailer-rear points kept (~25 s at 60 Hz, decimated below)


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
    st = spec["start"]
    sx, sz = st["tractor_rear_axle"]
    ex, ez = local_to_world(sx, sz, st["tractor_yaw"], 0, -3.0)
    ax.annotate("", (ex, ez), (sx, sz), arrowprops={"arrowstyle": "->", "color": "#4a90d9", "lw": 1.5})
    ax.text(sx, sz, "  C0", color="#4a90d9", fontsize=8, va="center")
    b = spec["box"]
    tx, tz = local_to_world(*b["opening_center"], b["into_yaw"], 0, -b["depth"] / 2)
    ax.text(tx, tz, "DOCK", color="#d4a017", fontsize=8, ha="center", va="center", rotation=90, alpha=0.7)
    pad = 3
    ax.set_xlim(min(p[0] for p in poly) - pad, max(p[0] for p in poly) + pad)
    ax.set_ylim(min(p[1] for p in poly) - pad, max(p[1] for p in poly) + pad)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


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
    fig.canvas.manager.set_window_title(f"CDL live map: {state.spec['name']}")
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
            w.geometry("+20+40")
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
    while plt.fignum_exists(fig.number):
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
    a = ap.parse_args(argv)
    spec = load_scenario(a.scenario)
    if not spec.get("world_origin") or None in spec["world_origin"].values():
        ap.error(f"{a.scenario} has no world_origin; anchor one first: python -m deploy.virtual anchor")
    ensure_hub()
    state = State(spec, a.rules)
    threading.Thread(target=reader, args=(state,), daemon=True).start()
    run_ui(state, top=not a.no_top)
    return 0


if __name__ == "__main__":
    sys.exit(main())
