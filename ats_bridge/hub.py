"""Telemetry fan-out: the plugin serves one TCP client at a time, so the autopilot and the live map cannot both
connect to it. The hub holds the one upstream connection (127.0.0.1:45890) and re-serves the same JSON lines on
127.0.0.1:45892 to any number of clients. A new client first gets the latest hello and config messages, as the
plugin does. ats_bridge.client.stream() uses the hub automatically when it is running.

    python -m ats_bridge.hub            (the live map starts it for you)

Ports follow CDL_PORT_BASE / CDL_TELEMETRY_PORT / CDL_HUB_PORT (ats_bridge.ports), e.g. for deploy.fake_server.
"""
import json
import queue
import socket
import sys
import threading
import time

from . import ports

UPSTREAM = ("127.0.0.1", ports.TELEMETRY)  # defaults; the live values come from upstream_addr() / hub_addr()
HUB = ("127.0.0.1", ports.HUB)
CLIENT_QUEUE = 2000  # lines; a client that falls this far behind is dropped


def upstream_addr():
    return ("127.0.0.1", ports.telemetry_port())


def hub_addr():
    return ("127.0.0.1", ports.hub_port())


class Hub:
    def __init__(self, upstream=None, listen=None, log=print):
        self.upstream, self.listen, self.log = upstream or upstream_addr(), listen or hub_addr(), log
        self.lock = threading.Lock()
        self.clients: list[queue.Queue] = []
        self.hello: bytes | None = None
        self.configs: dict[str, bytes] = {}
        self.running = True

    def bind(self):
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(self.listen)
        s.listen(8)
        return s

    def serve(self, lst):
        threading.Thread(target=self._accept, args=(lst,), daemon=True).start()
        while self.running:
            try:
                up = socket.create_connection(self.upstream, timeout=2)
            except OSError:
                time.sleep(0.5)
                continue
            up.settimeout(None)
            self.log(f"hub: upstream {self.upstream[1]} connected")
            with up, up.makefile("rb") as f:
                try:
                    for line in f:
                        if not line.endswith(b"\n"):
                            break
                        self._publish(line)
                except (ConnectionError, OSError):
                    pass
            self.log("hub: upstream closed; dropping clients and reconnecting")
            with self.lock:
                self.hello, self.configs = None, {}
                for q in self.clients:
                    q.put(None)
                self.clients = []

    def _publish(self, line: bytes):
        head = line[:40]
        if b'"t": "hello"' in head or b'"t":"hello"' in head:
            with self.lock:
                self.hello, self.configs = line, {}
        elif b'"config"' in head:
            try:
                cid = json.loads(line).get("id")
            except ValueError:
                cid = None
            if cid is not None:
                with self.lock:
                    self.configs[cid] = line
        with self.lock:
            clients = list(self.clients)
        for q in clients:
            try:
                q.put_nowait(line)
            except queue.Full:
                with self.lock:
                    if q in self.clients:
                        self.clients.remove(q)
                with q.mutex:  # too slow: drop its backlog and tell its thread to hang up
                    q.queue.clear()
                q.put_nowait(None)

    def _accept(self, lst):
        while self.running:
            try:
                c, _ = lst.accept()
            except OSError:
                return
            c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            q: queue.Queue = queue.Queue(CLIENT_QUEUE)
            with self.lock:
                first = ([self.hello] if self.hello else []) + list(self.configs.values())
                self.clients.append(q)
            threading.Thread(target=self._client, args=(c, q, first), daemon=True).start()

    def _client(self, c, q, first):
        try:
            with c:
                c.sendall(b"".join(first))
                while True:
                    line = q.get()
                    if line is None:
                        return
                    c.sendall(line)
        except OSError:
            pass
        finally:
            with self.lock:
                if q in self.clients:
                    self.clients.remove(q)


def running(addr=None) -> bool:
    try:
        socket.create_connection(addr or hub_addr(), timeout=0.2).close()
        return True
    except OSError:
        return False


def main(argv=None):
    hub = Hub()
    try:
        lst = hub.bind()
    except OSError:
        print(f"hub: port {hub.listen[1]} in use (already running?)")
        return 0
    print(f"hub: serving telemetry from {hub.upstream[1]} on {hub.listen[1]}")
    try:
        hub.serve(lst)
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
