"""python -m deploy.status: plugin and truck state, read-only. Same as python -m deploy.ats_driver status."""
import sys

from .ats_driver import main

if __name__ == "__main__":
    sys.exit(main(["status", *sys.argv[1:]]))
