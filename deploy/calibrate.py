"""Scripted calibration maneuvers at ~1 m/s, recorded to Parquet (device "plugin") for calibration/.

    python -m deploy.calibrate --yard-confirmed [--radius 30] [--cycles 4] [--creep 1.0] [--sim]

Plan (each segment then stops): forward straight; forward steering steps +-0.3 with straight gaps; reverse
back (trailer held in line by a hitch feedback); a forward sine sweep; reverse back; open-loop reverse straight;
reverse steps +-0.2, each followed by a forward straighten; reverse back; then --cycles R/F cycles with
alternating steering. Reverse segments end early when |hitch| passes --soft-hitch-deg (default 35;
the hard cap that aborts is 50). A segment whose straight-line end point would leave 80% of --radius around the
start is skipped. Leaving --radius aborts (brake, parking brake). Every row carries cmd.* columns plus
`segment` and `seg_name`; plan.json lists what ran.
"""
import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from .ats_driver import Abort, Driver, DriverConfig, connect

ROOT = Path(__file__).resolve().parents[1]


@dataclass
class Seg:
    name: str
    direction: int
    distance: float
    steer: object  # callable(s, st) -> steering, or a float
    straighten: bool = False  # forward until the hitch is straight

    def fn(self):
        return self.steer if callable(self.steer) else (lambda s, st, v=float(self.steer): v)


def hold_straight(k=1.5, max_steer=0.698):
    """Reverse with the trailer kept in line: steer against the hitch (hitch' ~ |v| sin(hitch)/L2 + |v| tan(d)/L1
    when reversing, so d = -k hitch with k > L1/L2 is stable)."""
    def f(s, st):
        return max(-0.6, min(0.6, -k * (st.hitch or 0.0) / max_steer))
    return f


def plan(cycles=4, sweep_amp=0.5, step=0.3, rev_step=0.2, rf_steer=0.25, rf_dist=3.0, max_steer=0.698):
    back = hold_straight(max_steer=max_steer)
    p = [Seg("fwd_straight", 1, 4.0, 0.0),
         Seg("fwd_step_left", 1, 3.0, step), Seg("fwd_gap", 1, 2.0, 0.0),
         Seg("fwd_step_right", 1, 3.0, -step), Seg("fwd_gap", 1, 2.0, 0.0),
         Seg("rev_return", -1, 12.0, back),
         Seg("fwd_sweep", 1, 8.0, lambda s, st: sweep_amp * math.sin(2 * math.pi * s / 8.0)),
         Seg("rev_return", -1, 8.0, back),
         Seg("rev_straight", -1, 3.0, 0.0),
         Seg("rev_step_left", -1, 2.5, rev_step), Seg("fwd_straighten", 1, 8.0, 0.0, True),
         Seg("rev_step_right", -1, 2.5, -rev_step), Seg("fwd_straighten", 1, 8.0, 0.0, True),
         Seg("rev_return", -1, 6.0, back)]
    for i in range(cycles):
        s = rf_steer if i % 2 == 0 else -rf_steer
        p += [Seg(f"rf{i}_rev", -1, rf_dist, s), Seg(f"rf{i}_fwd", 1, rf_dist, -s)]
    return p


def projected_ok(st, seg, anchor, radius):
    f = (-math.sin(st.yaw), -math.cos(st.yaw))
    end = (st.x + seg.direction * seg.distance * f[0], st.z + seg.direction * seg.distance * f[1])
    return math.dist(end, anchor) <= 0.8 * radius


def run(d: Driver, segments, radius, soft_hitch, show=print):
    d.set_anchor()
    log = []
    seg_idx = [0, ""]

    def tag(r):
        r["segment"], r["seg_name"] = seg_idx

    d.watch(tag)
    for i, seg in enumerate(segments):
        st = d.state()
        if not projected_ok(st, seg, d.anchor, radius):
            log.append({"i": i, "name": seg.name, "skipped": "geofence"})
            show(f"skip {seg.name}: would leave {0.8 * radius:.0f} m")
            continue
        seg_idx[:] = [i, seg.name]
        until = None
        if seg.direction < 0:
            def until(st):
                return st.hitch is not None and abs(st.hitch) > soft_hitch
        elif seg.straighten:
            def until(st):
                return st.hitch is not None and abs(st.hitch) < math.radians(3)
        t0 = d.clock()
        s, st = d.drive(seg.direction, seg.distance, seg.fn(), until=until)
        entry = {"i": i, "name": seg.name, "travelled_m": round(s, 2), "seconds": round(d.clock() - t0, 2),
                 "hitch_deg": None if st.hitch is None else round(math.degrees(st.hitch), 1)}
        log.append(entry)
        show(f"{seg.name}: {entry}")
    d.stop(park=True)
    return log


def main(argv=None, show=print):
    ap = argparse.ArgumentParser(prog="python -m deploy.calibrate", description=__doc__.split("\n")[0])
    ap.add_argument("--yard-confirmed", action="store_true")
    ap.add_argument("--radius", type=float, default=30.0, help="m around the start; leaving it aborts")
    ap.add_argument("--cycles", type=int, default=4)
    ap.add_argument("--creep", type=float, default=1.0)
    ap.add_argument("--speed-cap", type=float, default=2.0)
    ap.add_argument("--max-pedal", type=float, default=0.5)
    ap.add_argument("--hitch-cap-deg", type=float, default=50.0)
    ap.add_argument("--soft-hitch-deg", type=float, default=35.0)
    ap.add_argument("--reverse-swap", action="store_true")
    ap.add_argument("--max-steer", type=float, default=0.698, help="rad, bicycle (CHANNELS.md measurement)")
    ap.add_argument("--delay", type=float, default=0.0)
    ap.add_argument("--notes", default="")
    ap.add_argument("--out", type=Path, default=ROOT / "data/calibration")
    ap.add_argument("--sim", action="store_true", help="dry run in the in-process fake ATS")
    a = ap.parse_args(argv)
    if not a.yard_confirmed:
        sys.exit(f"refusing to move the truck: needs {a.radius:.0f} m of empty ground all round; pass --yard-confirmed")
    cfg = DriverConfig(creep=a.creep, speed_cap=a.speed_cap, max_pedal=a.max_pedal, geofence=a.radius,
                       hitch_cap=math.radians(a.hitch_cap_deg), reverse_swap=a.reverse_swap)
    if a.sim:
        from .fake_ats import FakeATS
        w = FakeATS()
        d = w.driver(cfg, show)
    else:
        inputs, tel = connect()
        time.sleep(max(a.delay, 0.0))
        d = Driver(inputs, tel, cfg, show=show)
    out = a.out / f"plugin_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    code, log = 0, []
    try:
        d.arm()
        d.start_recording()
        log = run(d, plan(a.cycles, max_steer=a.max_steer), a.radius, math.radians(a.soft_hitch_deg), show)
    except KeyboardInterrupt:
        d.emergency(Abort("Ctrl-C"))
        code = 1
    except Abort as e:
        d.emergency(e)
        log.append({"abort": e.reason})
        code = 2
    finally:
        path = d.save_recording(out / "attempt_001.parquet", notes=f"deploy.calibrate {a.notes}".strip(),
                                creep=a.creep, sim=a.sim)
        d.close()
    (out / "plan.json").write_text(json.dumps({"segments": log, "args": {k: str(v) for k, v in vars(a).items()}},
                                              indent=2) + "\n")
    show(f"saved {path} and {out / 'plan.json'}")
    return code


if __name__ == "__main__":
    sys.exit(main())
