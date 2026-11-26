"""python -m calibration data/SESSION/*.parquet [--json out.json]. All files must use the same rig."""
import argparse
import json
from pathlib import Path

from .data import windows
from .fit import calibrate

ap = argparse.ArgumentParser(prog="calibration", description=__doc__)
ap.add_argument("files", nargs="+")
ap.add_argument("--length", type=float, default=5.0)
ap.add_argument("--max-hitch", type=float, help="rad; drop windows beyond it (contact/skid region)")
ap.add_argument("--json")
a = ap.parse_args()
rep = calibrate(windows(a.files, a.length, max_hitch=a.max_hitch))
text = json.dumps(rep, indent=1)
print(text)
if a.json:
    Path(a.json).write_text(text + "\n")
