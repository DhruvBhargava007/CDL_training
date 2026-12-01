"""Best-effort live feed of the steering commands for deploy.inputs_view (UDP JSON on 127.0.0.1:45893).

Display only: a datagram that cannot be sent is dropped, and nothing here can block or fail the control loop.
"""
import json
import math
import socket
import time

from ats_bridge import ports

HOST, PORT = "127.0.0.1", ports.SHARE  # the live port is ports.share_port() (CDL_SHARE_PORT / CDL_PORT_BASE)
KEYS = ("cmd.steer", "cmd.human", "cmd.expert", "cmd.lam", "cmd.lam_eff", "cmd.motion", "cmd.reposition",
        "cmd.route")


def _num(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


class Publisher:
    def __init__(self, host=HOST, port=None, hz=30.0, clock=time.monotonic):
        port = port or ports.share_port()
        self.addr, self.period, self.clock, self.last = (host, port), 1.0 / hz, clock, -1e9
        try:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.sock.setblocking(False)
        except OSError:
            self.sock = None

    def send(self, cmd, steer_eff=None):
        now = self.clock()
        if self.sock is None or now - self.last < self.period:
            return
        self.last = now
        msg = {k.removeprefix("cmd."): _num(cmd.get(k)) for k in KEYS if k in cmd}
        msg["steer_eff"], msg["t"] = _num(steer_eff), now
        try:
            self.sock.sendto(json.dumps(msg).encode(), self.addr)
        except OSError:
            pass
