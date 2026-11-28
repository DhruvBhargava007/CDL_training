"""Check that the coach can read your keys (macOS global key state; Terminal needs Input Monitoring).

    uv run python -m deploy.keycheck [--keys left,right,up,down] [--seconds 20]

Press and hold each key (any window, ATS included). Prints when each key goes down and up, and OK once every
given key has been seen down. Use the same --keys as deploy.coach (plus your --stop-key, if any).
"""
import argparse
import sys
import time

from .coach import MAC_KEYCODES, mac_key_probe


def main(argv=None, probe=None, clock=time.monotonic, sleep=time.sleep):
    ap = argparse.ArgumentParser(prog="python -m deploy.keycheck")
    ap.add_argument("--keys", default="left,right,up,down", help="comma-separated: " + ", ".join(MAC_KEYCODES))
    ap.add_argument("--seconds", type=float, default=20.0)
    a = ap.parse_args(argv)
    names = [n.strip().lower() for n in a.keys.split(",") if n.strip()]
    bad = [n for n in names if n not in MAC_KEYCODES]
    if not names or bad:
        ap.error(f"unknown key {', '.join(bad) or '(none given)'}; known: {', '.join(MAC_KEYCODES)}")
    probe = probe or mac_key_probe()
    seen, last = {n: False for n in names}, {n: False for n in names}
    print(f"press {', '.join(names)} (each at least once) within {a.seconds:.0f} s ...", flush=True)
    end = clock() + a.seconds
    while clock() < end and not all(seen.values()):
        for n in names:
            down = probe(MAC_KEYCODES[n])
            if down != last[n]:
                print(f"  {n} {'down' if down else 'up'}", flush=True)
                last[n] = down
                seen[n] = seen[n] or down
        sleep(0.01)
    if all(seen.values()):
        print(f"OK: all {len(names)} keys are readable")
        return 0
    print("NOT SEEN: " + ", ".join(n for n, s in seen.items() if not s) +
          ". Give Terminal Input Monitoring permission (System Settings > Privacy & Security > Input Monitoring), "
          "quit and reopen Terminal, then try again.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
