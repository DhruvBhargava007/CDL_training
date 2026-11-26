"""Turns the message stream into a small number of console lines for `live`."""
import json
import math

from .recorder import flatten

POSE = ("truck.world.placement.x", "truck.world.placement.z", "truck.world.placement.yaw")


def missing(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v))


def _num(v, spec, unit="", scale=1.0):
    return "n/a" if missing(v) else f"{v * scale:{spec}}{unit}"


class LiveView:
    def __init__(self, period=0.25, heartbeat=10.0):
        self.period, self.heartbeat = period, heartbeat
        self.last_t, self.last_line = -math.inf, None
        self.seen = {}

    def feed(self, m: dict, now: float) -> str | None:
        """A line to print, or None."""
        if m["t"] != "frame":
            if m["t"] == "state":
                return None  # the frame lines already show paused
            if m["t"] == "config":
                old, self.seen[m["id"]] = self.seen.get(m["id"]), m["attrs"]
                if old == m["attrs"] or not (m["attrs"] or old):
                    return None
            return json.dumps({k: v for k, v in m.items() if k != "recv_us"})[:400]
        r = flatten(m)
        if m.get("paused"):
            line = "waiting: paused"
        elif any(missing(r.get(k)) for k in POSE):
            line = "waiting: loading (no truck pose)"
        else:
            deg = math.degrees(1)
            line = (f"v={_num(r.get('truck.speed'), '+.2f')} gear={_num(r.get('truck.engine.gear'), '.0f')} "
                    f"x={r[POSE[0]]:.2f} z={r[POSE[1]]:.2f} "
                    f"hitch={_num(r.get('hitch'), '+.1f', 'deg', deg)} "
                    f"in={_num(r.get('truck.input.steering'), '+.3f')} "
                    f"eff={_num(r.get('truck.effective.steering'), '+.3f')} "
                    f"left_wheel={_num(r.get('truck.wheel.steering.0'), '+.1f', 'deg', deg)}")
        if now - self.last_t < (self.heartbeat if line == self.last_line else self.period):
            return None
        self.last_t, self.last_line = now, line
        return line
