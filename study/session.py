"""Session runner: python -m study.session --participant P001 --attempts 5 --device wheel

Consent, then N attempts. Each attempt writes attempt_NNN.parquet and attempt_NNN.json. On a failure the
driver is asked to reload the previous checkpoint's save and the attempt continues in a new `segment`.
While an attempt is running, type a + Enter to abandon it or q + Enter to end the session.
"""
import argparse
import json
import os
import queue
import re
import sys
import threading
import time
from pathlib import Path

from ats_bridge.client import stream
from ats_bridge.recorder import attempt_meta, flatten, write
from ats_bridge.scorer import Rig, Scorer, ScoringError, load_scenario

from . import consent
from .reset import ManualReset

ROOT = Path(__file__).resolve().parents[1]


def participant_id(s: str) -> str:
    """Only pseudonymous codes, so that a name cannot end up in file paths or metadata."""
    if not re.fullmatch(r"P\d{3,6}", s):
        raise argparse.ArgumentTypeError("use a pseudonymous code such as P001, never a name or email")
    return s


def write_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    os.replace(tmp, path)


class Quit(Exception):
    pass


class Console:
    """Reads stdin on a thread so that the telemetry loop never blocks."""

    def __init__(self):
        self.q = queue.Queue()

    def start(self):
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in sys.stdin:
            self.q.put(line.strip().lower())
        self.q.put("q")  # end of input

    def poll(self):
        """Next line, or None. Raises Quit on q."""
        try:
            line = self.q.get_nowait()
        except queue.Empty:
            return None
        if line == "q":
            raise Quit
        return line

    def clear(self):
        """Drop stale lines, but not a request to quit."""
        while self.poll() is not None:
            pass


class Session:
    def __init__(self, messages, spec, out: Path, participant, attempts, reset, console,
                 frame="world", device=None, show=print):
        Scorer(spec, None, frame)  # null world_origin: fail before the participant starts
        self.messages, self.spec, self.out = iter(messages), spec, Path(out)
        self.participant, self.attempts = participant, attempts
        self.reset, self.console, self.frame, self.device, self.show = reset, console, frame, device, show
        self.hello, self.configs, self.events = {}, {}, []

    def _rows(self):
        """Flattened frames; other messages update the session state."""
        for m in self.messages:
            if m["t"] == "hello":
                self.hello = m
            elif m["t"] == "config":
                self.configs[m["id"]] = m["attrs"]
                self.events.append(m)
            elif m["t"] == "frame":
                yield flatten(m)
            else:
                self.events.append(m)

    def _save_name(self, checkpoint):
        return f"{self.spec['name']}_{checkpoint}"

    def _wait_ready(self, rows, checkpoint):
        """Reset, then wait for a drivable frame. False if the stream ended."""
        self.reset.begin(self._save_name(checkpoint))
        confirmed, told = False, False
        for row in rows:
            confirmed = confirmed or self.reset.poll()
            if not confirmed or row.get("paused"):
                continue
            try:
                Rig.build(self.spec, self.configs)
            except ScoringError as e:
                if not told:
                    self.show(f"waiting: {e}")
                    told = True
                continue
            if row.get("truck.world.placement.x") is not None and row.get("trailer.world.placement.x") is not None:
                return True
        return False

    def run_attempt(self, n: int) -> tuple[dict | None, bool]:
        """(result, keep going)."""
        rows = self._rows()
        if not self._wait_ready(rows, "C0"):
            return None, False
        self.events.clear()
        scorer = Scorer(self.spec, Rig.build(self.spec, self.configs), self.frame)
        configs, start = dict(self.configs), time.strftime("%Y-%m-%dT%H:%M:%S%z")
        log, log_events, segment, stop, go_on = [], [], 0, "disconnected", False
        self.show(f"--- attempt {n}/{self.attempts}: go ---")
        try:
            for row in rows:
                line = self.console.poll()
                if line == "a":
                    stop, go_on = "abandoned", True
                    break
                evs = scorer.feed(row)
                row["segment"] = segment
                row["event"] = ";".join(e.get("id") or e.get("reason") or e["kind"] for e in evs) or None
                log.append(row)
                for e in evs:
                    log_events.append({**e, "t": "score", "time_s": e["t"], "wall_us": row.get("wall_us"),
                                       "segment": segment})
                    self.show(f"  {e['t']:6.1f}s {e['kind']} {row['event']}")
                if scorer.status == "done":
                    stop, go_on = None, True
                    break
                if scorer.status == "failed":
                    if not self._wait_ready(rows, scorer.reset_checkpoint):
                        break
                    scorer.resume()
                    segment += 1
        except (Quit, KeyboardInterrupt):
            stop, go_on = "quit", False
        result = scorer.result()
        if stop:
            result["outcome"] = stop
        meta = attempt_meta(self.hello, device=self.device, participant=self.participant, attempt=n, started=start,
                            scenario=self.spec["name"], scenario_version=self.spec.get("version"),
                            frame=self.frame, outcome=result["outcome"])
        base = self.out / f"attempt_{n:03d}"
        if log:
            write(base.with_suffix(".parquet"), log, self.hello, configs, log_events + self.events, meta)
        write_json(base.with_suffix(".json"), {"attempt": meta, "result": result})
        self.show(f"attempt {n}: {result['outcome']}, {result['time_s']:.1f} s, "
                  f"{len(result['failures'])} failures, {result['pull_ups']} pull-ups")
        return result, go_on

    def run(self, info: dict) -> list[dict]:
        self.out.mkdir(parents=True, exist_ok=False)
        results = []
        session = {"participant": self.participant, "device": self.device, "planned_attempts": self.attempts,
                   "scenario": self.spec, **info}
        write_json(self.out / "session.json", session)
        for n in range(1, self.attempts + 1):
            try:
                r, go_on = self.run_attempt(n)
            except (Quit, KeyboardInterrupt):
                break
            if r is not None:
                results.append(r)
            if not go_on:
                break
        session |= {"outcomes": [r["outcome"] for r in results], "game": attempt_meta(self.hello)}
        write_json(self.out / "session.json", session)
        return results


def main(argv=None):
    ap = argparse.ArgumentParser(prog="study.session", description=__doc__.split("\n")[0])
    ap.add_argument("--participant", type=participant_id, required=True)
    ap.add_argument("--attempts", type=int, default=20)
    ap.add_argument("--device", choices=("keyboard", "wheel"), required=True)
    ap.add_argument("--scenario", type=Path, default=ROOT / "scenarios/alley_dock_v1.yaml")
    ap.add_argument("--frame", choices=("world", "scenario"), default="world")
    ap.add_argument("--consent-file", type=Path, help="IRB-approved text; without it a placeholder is shown")
    ap.add_argument("--out", type=Path, default=ROOT / "data/sessions")
    a = ap.parse_args(argv)
    try:
        spec = load_scenario(a.scenario)
        Scorer(spec, None, a.frame)
        agreed = consent.ask(a.consent_file)
    except (ScoringError, OSError) as e:
        sys.exit(f"cannot start: {e}")
    if agreed is None:
        sys.exit("No consent given; nothing was recorded.")
    console = Console()
    console.start()
    out = a.out / a.participant / time.strftime("%Y%m%d_%H%M%S")
    print("waiting for ATS (Ctrl-C to quit)", flush=True)
    s = Session(stream(), spec, out, a.participant, a.attempts, ManualReset(console), console, a.frame, a.device)
    s.run({"consent": agreed})
    print(f"saved in {out}")


if __name__ == "__main__":
    main()
