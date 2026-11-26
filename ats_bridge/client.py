import json
import socket
import time
from collections.abc import Iterator

HUB_PORT = 45892  # ats_bridge.hub: fan-out of the plugin stream (the plugin serves one client at a time)


def stream(host="127.0.0.1", port=None, retry=True) -> Iterator[dict]:
    """Yield plugin messages (adding recv_us to each), until the game closes the stream. port=None uses the
    telemetry hub when it is running, else the plugin (45890)."""
    while True:
        try:
            if port is None:
                try:
                    s = socket.create_connection((host, HUB_PORT), timeout=0.2)
                    break
                except OSError:
                    pass
            s = socket.create_connection((host, port or 45890), timeout=2)
            break
        except OSError:
            if not retry:
                raise
            time.sleep(0.5)
    s.settimeout(None)
    with s, s.makefile("rb") as f:
        try:
            for line in f:
                if not line.endswith(b"\n"):
                    return
                msg = json.loads(line)
                msg["recv_us"] = time.time_ns() // 1000
                yield msg
        except ConnectionError:
            return
