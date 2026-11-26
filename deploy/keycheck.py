"""Check that the coach can read your steering keys (macOS global key state; Terminal needs Input Monitoring).

    uv run python -m deploy.keycheck [--keys left,right] [--seconds 20]

Press and hold each key (any window, ATS included). Prints when each key goes down and up.
"""
import argparse
import sys
import time

from .coach import MAC_KEYCODES, KeysHuman


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m deploy.keycheck")
    ap.add_argument("--keys", default="left,right")
    ap.add_argument("--seconds", type=float, default=20.0)
    a = ap.parse_args(argv)
    names = a.keys.split(",")
    k = KeysHuman(*names)
    seen, last = {n: False for n in names}, {n: False for n in names}
    print(f"press {' and '.join(names)} within {a.seconds:.0f} s ...", flush=True)
    end = time.monotonic() + a.seconds
    while time.monotonic() < end and not all(seen.values()):
        for n in names:
            down = k.probe(MAC_KEYCODES[n])
            if down != last[n]:
                print(f"  {n} {'down' if down else 'up'}", flush=True)
                last[n] = down
                seen[n] = seen[n] or down
        time.sleep(0.01)
    if all(seen.values()):
        print("OK: both keys are readable")
        return 0
    print("NOT SEEN: " + ", ".join(n for n, s in seen.items() if not s) +
          ". Give Terminal Input Monitoring permission (System Settings > Privacy & Security > Input Monitoring), "
          "quit and reopen Terminal, then try again.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
