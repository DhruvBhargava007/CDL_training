"""Client and CLI for the input plugin (plugin/input). Steering is left-positive, [-1, 1].

Nothing is sent to the game until arm() succeeds. The plugin stops on its own if commands stop for 200 ms, so
every mode keeps sending until Ctrl-C (or --seconds), then disarms. v2 adds pedals (aforward, abackward in
[0, 1]) and button pulses (BUTTONS) on the semantical device; each is silent until commanded.
"""

import argparse
import contextlib
import json
import math
import socket
import sys
import time

from ats_bridge import ports

HOST, PORT = "127.0.0.1", ports.INPUT  # the live port is ports.input_port() (CDL_INPUT_PORT / CDL_PORT_BASE)
LIVE_HZ = 60.0
BUTTONS = ("parkingbrake", "gearreverse", "geardrive", "gear0", "quicksave", "quickload", "pause", "activate",
           "back", "j_up", "j_down", "j_left", "j_right", "menu", "gearup", "geardown", "drive", "reverse")


class InputError(RuntimeError):
    pass


class InputClient:
    def __init__(self, host=HOST, port=None, timeout=1.0):
        self.sock = socket.create_connection((host, port or ports.input_port()), timeout)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.timeout = timeout
        self._buf = b""

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):  # the plugin releases steering when the arming client disconnects
        self.sock.close()

    def send(self, **msg):
        # allow_nan=False: fail here rather than send invalid JSON
        self.sock.sendall(json.dumps(msg, allow_nan=False).encode() + b"\n")

    def recv(self, timeout=None):
        """Next message, or None on timeout."""
        end = time.monotonic() + (self.timeout if timeout is None else timeout)
        while b"\n" not in self._buf:
            left = end - time.monotonic()
            self.sock.settimeout(max(left, 1e-4))
            try:
                data = self.sock.recv(65536)
            except TimeoutError:
                if left <= 0:
                    return None
                continue
            finally:
                self.sock.settimeout(self.timeout)
            if not data:
                raise ConnectionError("plugin closed the connection")
            self._buf += data
        line, self._buf = self._buf.split(b"\n", 1)
        return json.loads(line)

    def drain(self):
        """Every message already waiting. Call regularly after subscribe()."""
        out = []
        while (m := self.recv(0)) is not None:
            out.append(m)
        return out

    def _ask(self, want, **msg):
        self.send(**msg)
        end = time.monotonic() + self.timeout
        while time.monotonic() < end:
            m = self.recv(max(end - time.monotonic(), 0))
            if m and m["t"] == "error":
                raise InputError(m["error"])
            if m and m["t"] == want:
                return m
        raise InputError(f"no {want} reply")

    def status(self):
        return self._ask("status", cmd="status")

    def arm(self, route="semantical", invert=False, slew=None, steer=True, max_pedal=None, pulse_ms=None,
            repeat=None):
        """steer=False leaves steering to the keyboard (pedals and buttons only). max_pedal caps both pedals in
        the plugin (default 0.5). pulse_ms is the default button pulse (120). repeat re-sends a held button every
        frame instead of once."""
        opt = {k: v for k, v in (("slew", slew), ("max_pedal", max_pedal), ("pulse_ms", pulse_ms),
                                 ("repeat", repeat)) if v is not None}
        self._ask("armed", cmd="arm", route=route, invert=invert, **({} if steer else {"steer": False}), **opt)

    def disarm(self):
        return self._ask("status", cmd="disarm")

    def subscribe(self):
        """Ask for one 'out' record per frame while armed (wall_us shares telemetry's clock)."""
        return self._ask("status", cmd="subscribe")

    def live(self, human=None, expert=None, lam=None, aforward=None, abackward=None):
        """Send at >= 20 Hz. Executed = lam*expert + (1-lam)*human, computed in the game frame. Any field may be
        left out; each input has its own 200 ms watchdog, and a pedal that is not sent is released."""
        msg = {k: v for k, v in (("human", human), ("aforward", aforward), ("abackward", abackward)) if v is not None}
        if expert is not None:
            msg |= {"expert": expert, "lam": lam}
        self.send(**msg)

    def press(self, name, ms=None):
        """Pulse a button (press, hold ms, release). Needs an armed semantical session."""
        self._ask("pressed", cmd="press", input=name, **({} if ms is None else {"ms": ms}))

    def release(self, name="pedals"):
        self.send(cmd="release", input=name)

    def park(self):
        """Any client: once the truck stands still and its parking brake is off, pulse the parking brake."""
        return self._ask("status", cmd="park")

    def constant(self, value):
        self.send(cmd="constant", value=value)

    def sine(self, amp=0.2, hz=0.1):
        self.send(cmd="sine", amp=amp, hz=hz)

    def blend(self, human=0.0, amp=0.2, hz=0.1):
        """Scripted 50/50 blend of a fixed human value and a sine expert."""
        self.send(cmd="blend", human=human, amp=amp, hz=hz)

    def ping(self):
        self.send(cmd="ping")


def run(c, a, log):
    c.arm(a.route, a.invert, a.slew)
    if a.command == "constant":
        c.constant(a.value)
    elif a.command == "sine":
        c.sine(a.amp, a.hz)
    elif a.command == "blend":
        c.blend(a.human, a.amp, a.hz)
    t0 = time.monotonic()
    nxt = t0
    last = "armed"
    sent = None
    while a.seconds is None or time.monotonic() - t0 < a.seconds:
        if a.command in ("arm", "step"):
            t = time.monotonic() - t0
            # arm: neutral pass-through. step: square wave for latency measurement.
            v = 0.0 if a.command == "arm" else math.copysign(a.amp, math.sin(math.pi * t / a.hold))
            c.live(v, 0.0, 0.0)
            if log and v != sent:  # same wall clock as 'out' records and telemetry
                log.write(json.dumps({"t": "sent", "wall_us": time.time_ns() // 1000, "value": v}) + "\n")
            sent = v
        else:
            c.ping()
        for m in c.drain():
            if m["t"] == "error":
                raise InputError(m["error"])
            if m["t"] == "out":
                last = m["state"]
                if log:
                    log.write(json.dumps(m) + "\n")
        if last == "disarmed":
            raise InputError("plugin disarmed")
        nxt = max(nxt + 1 / LIVE_HZ, time.monotonic())
        time.sleep(max(0.0, nxt - time.monotonic()))


def pedal(c, a):
    """Pedals only (keyboard keeps steering) for a.seconds, then release."""
    c.arm(steer=False, max_pedal=max(a.aforward, a.abackward, 0.05))
    t0 = time.monotonic()
    while time.monotonic() - t0 < a.seconds:
        c.live(aforward=a.aforward, abackward=a.abackward)
        for m in c.drain():
            if m["t"] == "error":
                raise InputError(m["error"])
        time.sleep(1 / LIVE_HZ)


def press(c, a):
    c.arm(steer=False)
    c.press(a.name, a.ms)
    end = time.monotonic() + (a.ms or 120) / 1000 + 0.15
    while time.monotonic() < end:  # keep the session alive until the release has been sent
        c.ping()
        time.sleep(1 / LIVE_HZ)


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m deploy.input_client", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="show plugin state")
    sub.add_parser("disarm", help="stop steering (works from any terminal)")
    sub.add_parser("park", help="parking brake on once stopped (works from any terminal)")
    s = sub.add_parser("pedal", help="hold pedals (semantical aforward/abackward) for --seconds")
    s.add_argument("--aforward", type=float, default=0.0)
    s.add_argument("--abackward", type=float, default=0.0)
    s.add_argument("--seconds", type=float, default=1.0)
    s.add_argument("--delay", type=float, default=0.0)
    s = sub.add_parser("press", help="pulse one button")
    s.add_argument("name", choices=BUTTONS)
    s.add_argument("--ms", type=float)
    s.add_argument("--delay", type=float, default=0.0)
    for name, text in (
        ("arm", "hold neutral steering"),
        ("constant", "fixed steering"),
        ("sine", "slow sine"),
        ("blend", "50/50 blend of a fixed human value and a sine expert"),
        ("step", "square wave sent as live messages, for latency"),
    ):
        s = sub.add_parser(name, help=text)
        s.add_argument("--route", choices=["semantical", "generic"], default="semantical")
        s.add_argument("--invert", action="store_true", help="flip sign sent to the game")
        s.add_argument("--slew", type=float, help="units/s, 0 = off (plugin default 4)")
        s.add_argument("--seconds", type=float, help="stop after this long (default: Ctrl-C)")
        s.add_argument("--delay", type=float, default=0.0, help="wait before arming, to focus the game")
        s.add_argument("--log", help="write per-frame output records to this JSONL file")
        if name == "constant":
            s.add_argument("--value", type=float, default=0.2, help="left positive")
        if name in ("sine", "blend", "step"):
            s.add_argument("--amp", type=float, default=0.2)
        if name in ("sine", "blend"):
            s.add_argument("--hz", type=float, default=0.1)
        if name == "blend":
            s.add_argument("--human", type=float, default=0.0)
        if name == "step":
            s.add_argument("--hold", type=float, default=1.0, help="seconds per level")
    a = p.parse_args(argv)
    port = ports.input_port()  # CDL_INPUT_PORT / CDL_PORT_BASE: tests and deploy.fake_server
    try:
        with InputClient(port=port) as c:
            if a.command in ("status", "disarm", "park"):
                print(json.dumps({"status": c.status, "disarm": c.disarm, "park": c.park}[a.command]()))
                return 0
            if a.command in ("pedal", "press"):
                try:
                    time.sleep(max(a.delay, 0.0))
                    (pedal if a.command == "pedal" else press)(c, a)
                except KeyboardInterrupt:
                    pass
                finally:
                    with contextlib.suppress(OSError, InputError):
                        c.disarm()
                return 0
            with open(a.log, "w") if a.log else contextlib.nullcontext() as log:
                try:
                    time.sleep(max(a.delay, 0.0))
                    c.subscribe()
                    run(c, a, log)
                except KeyboardInterrupt:
                    pass
                finally:
                    with contextlib.suppress(OSError, InputError):  # disconnecting also releases
                        c.disarm()
    except (OSError, InputError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
