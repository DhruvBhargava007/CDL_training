"""Recorder Parquet -> uniformly sampled replay windows."""
import json
from dataclasses import dataclass

import numpy as np
import pyarrow.parquet as pq

from ats_bridge.geometry import rig_params

DT = 1 / 30


@dataclass
class Windows:
    """Arrays (W, T). x, z: tractor rear axle; kx, kz: kingpin as seen from the trailer; tx, tz: trailer axle."""
    data: dict
    rig: dict          # config geometry: L1, hitch_offset, L2
    start: np.ndarray  # window start, s
    file: np.ndarray   # index of source file

    def __len__(self):
        return len(self.start)

    def pick(self, m):
        return Windows({k: v[m] for k, v in self.data.items()}, self.rig, self.start[m], self.file[m])


def bicycle_angle(left, right):
    """Ackermann: 1/tan(d) = mean of 1/tan(left), 1/tan(right). Written to stay finite near zero."""
    tl, tr = np.tan(left), np.tan(right)
    s = tl + tr
    safe = np.where(np.abs(s) < 1e-3, 1., s)
    return np.arctan(np.where((np.abs(s) < 1e-3) | (tl * tr <= 0), s / 2, 2 * tl * tr / safe))


def load_log(path):
    """One file -> dict of raw per-frame arrays with unpaused, connected frames, plus the config rig."""
    t = pq.ParquetFile(path).read()
    cfg = json.loads(t.schema.metadata[b"configs"])
    rig = rig_params(cfg)

    def col(k):
        if k not in t.column_names:
            raise ValueError(f"{path}: missing column {k}")
        return np.array([np.nan if v is None else v for v in t[k].to_pylist()], float)
    truck = cfg["truck"]
    steer, i = [], 0
    while f"wheel.position[{i}]" in truck:
        if truck.get(f"wheel.steerable[{i}]"):
            steer.append((truck[f"wheel.position[{i}]"], i))
        i += 1
    # the first steered axle, its left (-x) and right (+x) wheel
    z0 = min(p[2] for p, _ in steer)
    axle = sorted((p[0], i) for p, i in steer if abs(p[2] - z0) < 0.3)
    if len(axle) < 2 or not axle[0][0] < 0 < axle[-1][0]:
        raise ValueError(f"{path}: cannot identify left and right steered wheels")
    li, ri = axle[0][1], axle[-1][1]
    d = {"t": col("sim_us") / 1e6,
         "v": -col("truck.local.velocity.linear.z"),
         "steer": bicycle_angle(col(f"truck.wheel.steering.{li}"), col(f"truck.wheel.steering.{ri}")),
         "cmd": col("truck.effective.steering")}
    def body(name, back):
        x, z, y = (col(f"{name}.world.placement.{k}") for k in ("x", "z", "yaw"))
        return x + back * np.sin(y), z + back * np.cos(y), y   # backward = (sin yaw, cos yaw)
    d["x"], d["z"], d["yaw"] = body("truck", rig["tractor_rear_z"])
    d["tx"], d["tz"], d["tyaw"] = body("trailer", rig["trailer_axle_z"])
    d["kx"], d["kz"], _ = body("trailer", cfg["trailer.0"]["hook.position"][2])
    ok = (col("paused") == 0) & (col("trailer.connected") == 1) & np.all([np.isfinite(v) for v in d.values()], 0)
    d["ok"] = ok
    return d, rig


def segments(d, max_gap=0.1):
    """Contiguous slices: no pause, disconnect, time gap, or teleport."""
    idx = np.flatnonzero(d["ok"])
    idx = idx[np.concatenate(([True], np.diff(d["t"][idx]) > 1e-6))] if len(idx) else idx
    if len(idx) < 2:
        return []
    dt = np.diff(d["t"][idx])
    step = np.hypot(np.diff(d["x"][idx]), np.diff(d["z"][idx]))
    allowed = (np.abs(d["v"][idx[:-1]]) + 1.0) * dt + 0.3
    cut = np.flatnonzero((dt > max_gap) | (step > allowed)) + 1
    return np.split(idx, cut)


def windows(paths, length=5.0, stride=2.5, min_travel=1.0, max_hitch=None):
    """Windows may cross stops and direction changes; only (near-)motionless ones are dropped."""
    out, start, file, rigs = [], [], [], []
    keys = ("x", "z", "yaw", "tx", "tz", "tyaw", "kx", "kz", "v", "steer", "cmd")
    n = round(length / DT) + 1
    for fi, p in enumerate(paths):
        d, rig = load_log(p)
        rigs.append(rig)
        for s in segments(d):
            t = d["t"][s]
            grid = np.arange(t[0], t[-1], DT)
            r = {k: np.interp(grid, t, np.unwrap(d[k][s]) if k in ("yaw", "tyaw") else d[k][s]) for k in keys}
            for i in range(0, len(grid) - n + 1, round(stride / DT)):
                w = {k: v[i:i + n] for k, v in r.items()}
                if np.abs(w["v"]).sum() * DT >= min_travel and \
                        (max_hitch is None or np.abs(w["tyaw"] - w["yaw"] - 2 * np.pi * np.round(
                            (w["tyaw"] - w["yaw"]) / (2 * np.pi))).max() <= max_hitch):
                    out.append(w)
                    start.append(grid[i])
                    file.append(fi)
    if not out:
        raise ValueError("no usable replay windows")
    for r in rigs[1:]:
        if any(abs(r[k] - rigs[0][k]) > 0.02 for k in ("L1", "hitch_offset", "L2")):
            raise ValueError("files use different rigs; calibrate each rig separately")
    return Windows({k: np.stack([w[k] for w in out]) for k in keys}, rigs[0], np.array(start), np.array(file))
