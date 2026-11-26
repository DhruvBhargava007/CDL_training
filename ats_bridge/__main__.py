"""python -m ats_bridge {live|record|report|plot|score}"""
import argparse
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np

from .client import stream
from .geometry import local_to_world, rig_params
from .liveview import LiveView
from .recorder import attempt_meta, flatten, load, write


def live(_):
    view = LiveView()
    print("waiting for ATS (Ctrl-C to quit)", flush=True)
    for m in stream():
        line = view.feed(m, time.monotonic())
        if line:
            print(line, flush=True)
    print("stream closed by the game", flush=True)


def record(a):
    session = Path(a.out) / time.strftime("%Y%m%d_%H%M%S")
    toggle = threading.Event()
    if not a.seconds:
        def keys():
            while True:
                input()
                toggle.set()
        threading.Thread(target=keys, daemon=True).start()
        print("Waiting for ATS. Press Enter to start/stop each attempt; Ctrl-C to quit.", flush=True)
    hello, configs, rows, events, n, active = {}, {}, [], [], 0, bool(a.seconds)

    def save():
        nonlocal n
        if rows:
            n += 1
            p = session / f"attempt_{n:03d}.parquet"
            write(p, rows, hello, configs, events, attempt_meta(hello, device=a.device, notes=a.notes))
            print(f"saved {p} ({len(rows)} frames)", flush=True)
        rows.clear()
        events.clear()
    try:
        for m in stream():
            if toggle.is_set():
                toggle.clear()
                active = not active
                print("RECORDING" if active else "stopped", flush=True)
                if not active:
                    save()
            if m["t"] == "hello":
                hello = m
                print("connected:", m["game_name"], "unavailable:", m["unavailable"], flush=True)
            elif m["t"] == "config":
                configs[m["id"]] = m["attrs"]
                if active:
                    events.append(m)
            elif m["t"] != "frame":
                if active:
                    events.append(m)
            elif active:
                rows.append(flatten(m))
                if a.seconds and (rows[-1]["wall_us"] - rows[0]["wall_us"]) > a.seconds * 1e6:
                    break
    except KeyboardInterrupt:
        pass
    finally:
        save()


def col(t, k):
    return np.array([np.nan if v is None else v for v in t[k].to_pylist()], dtype=float)


def report(a):
    for p in a.files:
        t, meta = load(p)
        print(f"\n{p}: {t.num_rows} frames, paused {col(t, 'paused').mean():.1%}, "
              f"unavailable {meta['hello'].get('unavailable')}")
        print("  " + ", ".join(f"{k}={meta['attempt'].get(k) or 'n/a'}" for k in
                               ("game_version", "plugin_version", "device", "notes")))
        dt = np.diff(col(t, "wall_us")) / 1e3
        lat = (col(t, "recv_us") - col(t, "wall_us")) / 1e3
        if len(dt):
            print(f"  rate {1e3 / dt.mean():.1f} Hz; dt p50/p99/max {np.median(dt):.1f}/"
                  f"{np.percentile(dt, 99):.1f}/{dt.max():.1f} ms")
        print(f"  plugin->python p50/p99 {np.median(lat):.2f}/{np.percentile(lat, 99):.2f} ms; "
              f"seq gaps {int((np.diff(col(t, 'seq')) - 1).sum())}")
        try:
            print("  rig", rig_params(meta["configs"]))
        except (KeyError, ValueError) as e:
            print("  rig geometry unavailable:", e)
        k = "truck.world.placement.x"
        still = (np.abs(col(t, "truck.speed")) < 1e-3) & (col(t, "paused") == 0) if k in t.column_names else []
        if np.sum(still) > 30:
            print(f"  std of x over all stationary frames {np.nanstd(col(t, k)[still]):.6f} m "
                  "(noise only if truck stayed in one spot)")


def plot(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for p in a.files:
        t, meta = load(p)
        fig, (ax, ah) = plt.subplots(1, 2, figsize=(12, 5))
        try:
            rig = rig_params(meta["configs"])
        except (KeyError, ValueError):
            rig = {"tractor_rear_z": 0, "trailer_axle_z": 0}
        for body, off, c in (("truck", "tractor_rear_z", "C0"), ("trailer", "trailer_axle_z", "C1")):
            if f"{body}.world.placement.x" not in t.column_names:
                continue
            q = [col(t, f"{body}.world.placement.{k}") for k in ("x", "z", "yaw")]
            w = np.array([local_to_world(x, z, y, 0, rig[off]) for x, z, y in zip(*q)])
            ax.plot(w[:, 0], w[:, 1], c, label=f"{body} axle")
        ax.invert_yaxis()
        ax.set(aspect="equal", xlabel="x east (m)", ylabel="z south (m)")
        ax.legend()
        if "hitch" in t.column_names:
            ah.plot((col(t, "wall_us") - col(t, "wall_us")[0]) / 1e6, np.degrees(col(t, "hitch")))
        ah.set(xlabel="time (s)", ylabel="hitch (deg)")
        out = Path(p).with_suffix(".png")
        fig.savefig(out, dpi=130)
        plt.close(fig)
        print(out)


def score(a):
    from .scorer import ScoringError, load_scenario, score_file
    try:
        spec = load_scenario(a.scenario)
        results = {str(p): score_file(p, spec, a.frame) for p in a.files}
    except (ScoringError, OSError) as e:
        sys.exit(f"cannot score: {e}")
    print(json.dumps(results, indent=2))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ats_bridge")
    sub = ap.add_subparsers(required=True)
    sub.add_parser("live").set_defaults(f=live)
    r = sub.add_parser("record")
    r.add_argument("--out", default="data")
    r.add_argument("--seconds", type=float)
    r.add_argument("--device", choices=("keyboard", "wheel", "plugin"), help="input device used")
    r.add_argument("--notes", help="free text stored in the file; no personal details")
    r.set_defaults(f=record)
    for nm, fn in (("report", report), ("plot", plot), ("score", score)):
        s = sub.add_parser(nm)
        s.add_argument("files", nargs="+")
        s.set_defaults(f=fn)
    s.add_argument("--scenario", default=Path(__file__).parents[1] / "scenarios/alley_dock_v1.yaml")
    s.add_argument("--frame", choices=("world", "scenario"), default="world",
                   help="frame of the logged poses; world needs a surveyed world_origin")
    a = ap.parse_args(argv)
    try:
        a.f(a)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
