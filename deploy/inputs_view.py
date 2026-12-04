"""Small always-on-top window: human vs machine steering and the share of control, live during deploy runs.

    uv run python -m deploy.inputs_view [--geometry 644x300+1084+776]

Reads the display-only UDP feed every deploy runner sends (deploy.share, 127.0.0.1:45893, or CDL_SHARE_PORT / CDL_PORT_BASE). Read-only: it never
sends input. Rows: Human (learner command) and Machine (expert command). "control" is the coach's blending
weight lam: the truck steers lam * machine + (1 - lam) * human. Modes: COACHING (blend), EXPERT DRIVING (deploy.expert),
AUTOPILOT · route to set-up (the route phase that starts every attempt; COACHING · route to set-up when the learner
is blended with the route tracker), AUTOPILOT · driving back (rescue drive-backs), waiting.
"""
import argparse
import collections
import json
import os
import socket
import time
import tkinter as tk

from ats_bridge import ports

from .share import HOST

HUMAN, MACHINE, TRUCK = "#E8833A", "#3A7BD5", "#333333"
TRACK, GRID, BG, MUTED = "#E6E6E6", "#BBBBBB", "#FFFFFF", "#777777"
WINDOW_S, STALE_S = 15.0, 1.0


class Feed:
    def __init__(self, host=HOST, port=None):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind((host, port or ports.share_port()))  # CDL_SHARE_PORT / CDL_PORT_BASE
        self.sock.setblocking(False)

    def drain(self):
        out = []
        while True:
            try:
                data, _ = self.sock.recvfrom(65536)
            except (BlockingIOError, OSError):
                return out
            try:
                out.append(json.loads(data))
            except ValueError:
                pass


def interpret(m):
    """Feed message -> (mode, human, machine, truck, lam). Steering left-positive in [-1, 1]; None if absent."""
    truck = m.get("steer")
    if m.get("reposition"):
        return "AUTOPILOT · driving back to the set-up", None, truck, truck, 1.0
    if m.get("human") is not None:
        lam = m.get("lam_eff") if m.get("lam_eff") is not None else m.get("lam")
        return ("COACHING · route to set-up" if m.get("route") else "COACHING"), m["human"], m.get("expert"), \
            truck, lam
    if m.get("route"):
        return "AUTOPILOT · route to set-up", None, truck, truck, 1.0
    return "EXPERT DRIVING", None, truck, truck, 1.0


class View:
    def __init__(self, root, feed):
        self.root, self.feed = root, feed
        self.c = tk.Canvas(root, bg=BG, highlightthickness=0)
        self.c.pack(fill="both", expand=True)
        self.last, self.t_last = None, -1e9
        self.hist = collections.deque()  # (wall t, human, machine, truck, lam)
        root.after(33, self.tick)

    def tick(self):
        now = time.monotonic()
        for m in self.feed.drain():
            self.last, self.t_last = m, now
            mode, h, e, x, lam = interpret(m)
            self.hist.append((now, h, e, x, lam, mode))
        while self.hist and now - self.hist[0][0] > WINDOW_S:
            self.hist.popleft()
        self.draw(now)
        self.root.after(33, self.tick)

    # -- drawing helpers
    def gauge(self, y, label, colour, v, x0, x1):
        c, mid = self.c, (x0 + x1) / 2
        c.create_text(12, y, text=label, anchor="w", font=("Helvetica", 13, "bold"), fill=colour)
        c.create_rectangle(x0, y - 7, x1, y + 7, fill=TRACK, outline="")
        c.create_line(mid, y - 11, mid, y + 11, fill=GRID)
        if v is None:
            c.create_text(x1 + 8, y, text="—", anchor="w", font=("Helvetica", 12), fill=MUTED)
            return
        v = max(-1.0, min(1.0, v))
        px = mid - v * (x1 - x0) / 2  # left-positive: +1 is drawn on the left
        c.create_rectangle(min(px, mid), y - 7, max(px, mid), y + 7, fill=colour, outline="")
        c.create_line(px, y - 11, px, y + 11, fill=colour, width=3)
        side = "L" if v > 0.02 else "R" if v < -0.02 else ""
        c.create_text(x1 + 8, y, text=f"{abs(v) * 100:3.0f}% {side}", anchor="w", font=("Menlo", 12), fill=TRUCK)

    def share(self, y, label, m_share, x0, x1):
        c = self.c
        c.create_text(12, y, text=label, anchor="w", font=("Helvetica", 12), fill=MUTED)
        if m_share is None:
            c.create_rectangle(x0, y - 9, x1, y + 9, fill=TRACK, outline="")
            return
        m_share = max(0.0, min(1.0, m_share))
        xm = x0 + m_share * (x1 - x0)
        c.create_rectangle(x0, y - 9, xm, y + 9, fill=MACHINE, outline="")
        c.create_rectangle(xm, y - 9, x1, y + 9, fill=HUMAN, outline="")
        if m_share >= 0.12:
            c.create_text(x0 + 6, y, text=f"machine {m_share * 100:.0f}%", anchor="w", fill="white",
                          font=("Helvetica", 11, "bold"))
        if m_share <= 0.88:
            c.create_text(x1 - 6, y, text=f"human {(1 - m_share) * 100:.0f}%", anchor="e", fill="white",
                          font=("Helvetica", 11, "bold"))

    def draw(self, now):
        c = self.c
        c.delete("all")
        w, hgt = max(c.winfo_width(), 300), max(c.winfo_height(), 200)
        live = self.last is not None and now - self.t_last < STALE_S
        mode, h, e, _, lam = interpret(self.last) if live else ("waiting for a run", None, None, None, None)
        motion = (self.last or {}).get("motion") if live else None
        dirn = {1: "forward", -1: "reverse", 0: "stopped"}.get(int(motion) if motion is not None else 99, "")
        c.create_text(12, 16, text=mode, anchor="w", font=("Helvetica", 15, "bold"),
                      fill=TRUCK if live else MUTED)
        c.create_text(w - 12, 16, text=dirn, anchor="e", font=("Helvetica", 13), fill=MUTED)
        c.create_text(w - 12, 34, text="steering   L ◀ ─ ▶ R", anchor="e", font=("Helvetica", 10), fill=MUTED)

        x0, x1 = 100, w - 92
        self.gauge(58, "Human", HUMAN, h, x0, x1)
        self.gauge(88, "Machine", MACHINE, e, x0, x1)
        self.share(124, "control", lam, x0, x1)

        # strip chart: last WINDOW_S seconds
        top, bot = 150, hgt - 10
        if bot - top < 40:
            return
        c.create_rectangle(x0, top, x1, bot, outline=GRID)
        ym = (top + bot) / 2
        c.create_line(x0, ym, x1, ym, fill=TRACK)
        c.create_text(12, top + 8, text=f"last {WINDOW_S:.0f} s", anchor="w", font=("Helvetica", 10), fill=MUTED)
        c.create_text(x0 - 4, top + 6, text="L", anchor="e", font=("Helvetica", 9), fill=MUTED)
        c.create_text(x0 - 4, bot - 6, text="R", anchor="e", font=("Helvetica", 9), fill=MUTED)
        for idx, colour, width in ((1, HUMAN, 2), (2, MACHINE, 2)):
            pts = []
            for row in self.hist:
                v = row[idx]
                if v is None:
                    if len(pts) >= 4:
                        c.create_line(*pts, fill=colour, width=width)
                    pts = []
                    continue
                px = x1 - (now - row[0]) / WINDOW_S * (x1 - x0)
                pts += [px, ym - max(-1.0, min(1.0, v)) * (bot - top) / 2 * 0.95]
            if len(pts) >= 4:
                c.create_line(*pts, fill=colour, width=width)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--geometry", default="644x300+1084+776", help="Tk geometry WxH+X+Y")
    ap.add_argument("--no-top", action="store_true", help="do not keep the window on top")
    a = ap.parse_args(argv)
    root = tk.Tk()
    tag = f" [fake game {os.environ['CDL_PORT_BASE']}]" if os.environ.get("CDL_PORT_BASE") else ""
    root.title(f"CDL coach: human vs machine{tag}")
    root.geometry(a.geometry)
    if not a.no_top:
        root.attributes("-topmost", True)
    View(root, Feed())
    root.bind("q", lambda _: root.destroy())
    root.mainloop()


if __name__ == "__main__":
    main()
