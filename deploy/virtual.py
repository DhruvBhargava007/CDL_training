"""Virtual alley dock: anchor scenarios/alley_dock_v1.yaml at the truck's current pose in an open lot.

    python -m deploy.virtual anchor --yard-confirmed [--scenario scenarios/alley_dock_v1.yaml] [--sim]

Park where the whole yard fits (it is printed in world coordinates before anything is written), engine on,
parking brake on, trailer attached and straight. world_origin is computed so that the tractor rear axle is
exactly at spec.start; the tractor, trailer and their footprints in the game then score like lofisim. There are
no cones or markings in the game: the scorer checks them geometrically, so nothing stops the truck physically.
The rig section is updated with L1, hitch offset and L2 from the config events (overhangs and widths stay).
Writes scenarios/<name>_virtual_<timestamp>.yaml (a new file; the base spec is never edited).
"""
import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import yaml

from ats_bridge.geometry import local_to_world, rig_params, wrap

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "scenarios/alley_dock_v1.yaml"
SLOT_FILE = ROOT / "data/deploy/quickslot.json"


class AnchorError(ValueError):
    pass


def origin_for(start_xz, start_yaw, x, z, yaw):
    """world_origin (x, z, yaw) that maps the world pose (x, z, yaw) onto the scenario start pose."""
    oyaw = wrap(yaw - start_yaw)
    c, s = math.cos(oyaw), math.sin(oyaw)
    sx, sz = start_xz
    return x - (c * sx + s * sz), z - (-s * sx + c * sz), oyaw


def to_world(origin, px, pz):
    return local_to_world(*origin, px, pz)


def anchor(base: dict, st, configs: dict, stamp: str, max_hitch=0.0524, max_steer=None) -> dict:
    """New spec anchored at TruckState st. Raises AnchorError if the rig is not ready."""
    if st.hitch is None:
        raise AnchorError("no trailer attached")
    if abs(st.hitch) > max_hitch:
        raise AnchorError(f"trailer not straight: hitch {math.degrees(st.hitch):.1f} deg")
    if abs(st.v) > 0.05 or not st.parking:
        raise AnchorError("stop and set the parking brake first")
    spec = copy.deepcopy(base)
    start = spec["start"]
    ox, oz, oyaw = origin_for(start["tractor_rear_axle"], start["tractor_yaw"], st.x, st.z, st.yaw)
    rp = rig_params(configs)
    spec["rig"]["config_raw"] = {k: round(rp[k], 4) for k in ("L1", "hitch_offset", "L2")}
    if not spec["rig"].get("calibrated"):  # a calibrated base keeps its fitted values
        spec["rig"]["tractor"]["L1"] = round(rp["L1"], 4)
        spec["rig"]["tractor"]["hitch_offset"] = round(rp["hitch_offset"], 4)
        spec["rig"]["trailer"]["L2"] = round(rp["L2"], 4)
    if max_steer is not None:
        spec["rig"]["max_steer"] = max_steer
    start["hitch"] = float(st.hitch)
    spec["name"] = f"{base['name']}_virtual_{stamp}"
    spec["status"] = "virtual"
    spec["world_origin"] = {"x": float(ox), "z": float(oz), "yaw": float(oyaw)}
    spec["virtual"] = {
        "base": base["name"], "base_version": base.get("version"), "anchored_at": stamp,
        "anchor_world": {"x": float(st.x), "z": float(st.z), "yaw": float(st.yaw), "hitch": float(st.hitch)},
        "yard_world": [[round(v, 2) for v in to_world((ox, oz, oyaw), *p)] for p in spec["yard"]["polygon"]],
        "box_world": [round(v, 2) for v in to_world((ox, oz, oyaw), *spec["box"]["opening_center"])],
        "note": "rig L1/hitch_offset/L2 from config events; overhangs and widths from the base spec",
    }
    return spec


def write_spec(spec: dict, out_dir=ROOT / "scenarios") -> Path:
    path = Path(out_dir) / f"{spec['name']}.yaml"
    if path.exists():
        raise FileExistsError(path)
    head = (f"# Virtual scenario derived from {spec['virtual']['base']} by deploy.virtual. Do not edit geometry "
            "here: edit the base spec and re-anchor.\n")
    path.write_text(head + yaml.safe_dump(spec, sort_keys=False))
    return path


def start_pose_world(spec):
    o = spec["world_origin"]
    origin = (o["x"], o["z"], o["yaw"])
    x, z = to_world(origin, *spec["start"]["tractor_rear_axle"])
    return x, z, wrap(spec["start"]["tractor_yaw"] + o["yaw"])


# ---- obstacles (schema: lofisim.scenario; capture: deploy.obstacles) ------------------
def origin_of(spec):
    o = spec.get("world_origin") or {}
    if any(o.get(k) is None for k in ("x", "z", "yaw")):
        raise ValueError(f"{spec.get('name')}: no world_origin (not a virtual/anchored spec)")
    return o["x"], o["z"], o["yaw"]


def obstacles_world(spec):
    """Every obstacle of the spec in ATS world coordinates (scenario-frame `obstacles` converted with world_origin,
    plus `obstacles_world` as given). For maps and for checking captured geometry."""
    from lofisim.scenario import check_obstacle, obstacle_to_world
    origin = origin_of(spec)
    return [obstacle_to_world(check_obstacle(o), origin) for o in spec.get("obstacles") or []] + \
        [check_obstacle(o) for o in spec.get("obstacles_world") or []]


def obstacles_scenario(spec):
    """Every obstacle of the spec in the scenario frame (what lofisim and the scorer check)."""
    from lofisim.scenario import obstacles_of
    return obstacles_of(spec)


def add_obstacles(spec, obstacles, world=True):
    """Copy of spec with obstacles appended: world=True to `obstacles_world` (real objects captured in the game,
    fixed in the world when re-anchored), else to `obstacles` (scenario frame, virtual)."""
    from lofisim.scenario import check_obstacle
    out = copy.deepcopy(spec)
    if world:
        origin_of(out)  # must be anchored
    key = "obstacles_world" if world else "obstacles"
    out[key] = list(out.get(key) or []) + [_plain(check_obstacle(o)) for o in obstacles]
    return out


def _plain(o):
    return {k: ([round(float(v), 4) for v in val] if isinstance(val, (list, tuple)) else
                round(float(val), 5) if isinstance(val, float) else val) for k, val in o.items()}


def geofence(spec, margin=5.0):
    """(centre world xz, radius) covering the yard polygon."""
    o = spec["world_origin"]
    pts = [to_world((o["x"], o["z"], o["yaw"]), *p) for p in spec["yard"]["polygon"]]
    cx, cz = sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts)
    return (cx, cz), max(math.dist((cx, cz), p) for p in pts) + margin


# ---- quicksave bookkeeping across runs ---------------------------------------
def load_slot(spec_name, path=SLOT_FILE):
    try:
        d = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
    return d if d.get("scenario") == spec_name else None


def store_slot(spec_name, holds, pose, path=SLOT_FILE):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"scenario": spec_name, "holds": holds, "pose": pose,
                                "time": time.strftime("%Y-%m-%dT%H:%M:%S")}))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m deploy.virtual", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    s = sub.add_parser("anchor")
    s.add_argument("--scenario", type=Path, default=BASE)
    s.add_argument("--yard-confirmed", action="store_true")
    s.add_argument("--max-steer", type=float, help="rad, bicycle; default: the base spec's")
    s.add_argument("--out", type=Path, default=ROOT / "scenarios")
    s.add_argument("--sim", action="store_true", help="anchor in the in-process fake ATS (dry run)")
    a = ap.parse_args(argv)
    if not a.yard_confirmed:
        sys.exit("park in an empty open lot where the printed yard fits, then pass --yard-confirmed")
    from ats_bridge.scorer import load_scenario

    from .ats_driver import Telemetry, truck_state
    base = load_scenario(a.scenario)
    if a.sim:
        from .fake_ats import FakeATS
        tel = FakeATS().tel
    else:
        tel = Telemetry().start()
        if not tel.wait(0, 5.0):
            sys.exit("no telemetry (ATS running, telemetry plugin installed, no other client connected?)")
        time.sleep(0.3)  # config events
    st = truck_state(tel.row, tel.configs)
    try:
        spec = anchor(base, st, tel.configs, time.strftime("%Y%m%d_%H%M%S"), max_steer=a.max_steer)
    except (AnchorError, KeyError, ValueError) as e:
        sys.exit(f"cannot anchor: {e}")
    print("yard corners in world x, z (check they are open ground):")
    for p in spec["virtual"]["yard_world"]:
        print("   ", p)
    print("box opening centre:", spec["virtual"]["box_world"], " rig:", spec["rig"]["tractor"], spec["rig"]["trailer"])
    path = write_spec(spec, a.out)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
