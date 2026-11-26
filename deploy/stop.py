"""python -m deploy.stop: emergency stop from any terminal. Ends any plugin session, brakes to a standstill and
sets the parking brake; if another program holds the telemetry stream, the plugin's own fail-safe parks."""
import sys

from .ats_driver import main

if __name__ == "__main__":
    sys.exit(main(["stop", *sys.argv[1:]]))
