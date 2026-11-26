"""Pose conventions. Yaw is CCW from north: forward = (-sin yaw, -cos yaw) in (x, z)."""
import math


def wrap(a: float) -> float:
    """Wrap to (-pi, pi]."""
    return math.pi - (math.pi - a) % (2 * math.pi)


def hitch(tractor_yaw: float, trailer_yaw: float) -> float:
    return wrap(trailer_yaw - tractor_yaw)


def local_to_world(x: float, z: float, yaw: float, lx: float, lz: float) -> tuple[float, float]:
    """SCS local frame: +x right, +z backward."""
    c, s = math.cos(yaw), math.sin(yaw)
    return x + c * lx + s * lz, z - s * lx + c * lz


def rig_params(configs: dict) -> dict:
    """L1, hitch offset (positive ahead of rear axle) and L2 in metres, from config events."""
    def wheels(c):
        i, out = 0, []
        while f"wheel.position[{i}]" in c:
            if c.get(f"wheel.simulated[{i}]", True):
                out.append((c[f"wheel.position[{i}]"][2], c.get(f"wheel.steerable[{i}]", False)))
            i += 1
        return out

    truck, trailer = configs["truck"], configs["trailer.0"]
    tw = wheels(truck)
    front = [z for z, s in tw if s]
    rear = [z for z, s in tw if not s]
    axle = [z for z, s in wheels(trailer) if not s]
    if not (front and rear and axle):
        raise ValueError("config lacks steerable/rear/trailer wheels")
    def mean(v): return sum(v) / len(v)
    return {"L1": mean(rear) - mean(front), "hitch_offset": mean(rear) - truck["hook.position"][2],
            "L2": mean(axle) - trailer["hook.position"][2],
            "tractor_rear_z": mean(rear), "trailer_axle_z": mean(axle)}
