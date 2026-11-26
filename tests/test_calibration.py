import json
import math
import subprocess
import sys

import numpy as np
import pytest

from calibration.data import bicycle_angle, windows
from calibration.fit import calibrate, steering_response
from calibration.synthetic import ackermann, write_log


@pytest.mark.parametrize("d", [-.6, -.2, -1e-4, 0., 1e-4, .3, .6])
def test_bicycle_angle_inverts_ackermann(d):
    left, right = ackermann(d, 5.8, 2.0)
    assert bicycle_angle(np.array(left), np.array(right)) == pytest.approx(d, abs=1e-7)


@pytest.fixture(scope="module")
def logs(tmp_path_factory):
    d = tmp_path_factory.mktemp("logs")
    out = []
    for s in range(3):
        out.append(d / f"a{s}.parquet")
        write_log(out[-1], seed=s, noise=0.005)
    return out


def test_recovers_known_parameters(logs):
    from calibration.fit import fit, split
    w = windows(logs)
    train, held = split(w)
    assert not set(train.file) & set(held.file)
    th, sigma = fit(train, [6.7, 0., 10.5, 1., 0., 1.])
    assert th[0] == pytest.approx(5.8, abs=.06)
    assert th[1] == pytest.approx(.4, abs=.03)
    assert th[2] == pytest.approx(12.0, abs=.12)
    assert th[5] == pytest.approx(1., abs=.005)
    assert (sigma >= 0).all()


def test_report_and_steering(logs):
    rep = calibrate(windows(logs))
    assert rep["meets_exit_criteria"]
    assert rep["rmse_held_out"]["trailer_pos_m"] < .05 and rep["rmse_held_out"]["hitch_deg"] < .5
    assert rep["steering"]["max_steer"] == pytest.approx(.6, rel=1e-3)
    lo, hi = rep["randomization_ranges"]["L1"]
    assert lo <= rep["params"]["L1"] <= hi


def test_pause_splits_windows(logs):
    from calibration.data import load_log, segments
    d, _ = load_log(logs[0])
    d["x"] = d["x"].copy()
    d["x"][1200:] += 5  # a teleport (save reload)
    segs = segments(d)
    assert len(segs) == 2 and segs[1][0] == 1200 and d["ok"].sum() == len(d["ok"]) - 5


def test_single_file_split_has_no_overlap(logs):
    from calibration.fit import split
    tr, he = split(windows(logs[:1]))
    assert len(tr) and len(he) and all(abs(a - b) >= 5 - 1e-6 for a in tr.start for b in he.start)
    assert steering_response(tr)["max_steer"] == pytest.approx(.6, rel=1e-3)


def test_refuses_mixed_rigs(logs, tmp_path):
    p = tmp_path / "b.parquet"
    write_log(p, L2=8.0, T=10)
    with pytest.raises(ValueError, match="different rigs"):
        windows([logs[0], p])


def test_cli(logs, tmp_path):
    out = tmp_path / "r.json"
    subprocess.run([sys.executable, "-m", "calibration", *map(str, logs[:2]), "--json", out], check=True,
                   capture_output=True)
    assert math.isfinite(json.loads(out.read_text())["params"]["L2"])


def test_rmse_by_direction_and_stop_windows_kept(logs):
    from calibration.fit import direction
    w = windows(logs)
    assert set(direction(w)) == {0, 1, 2}
    assert len(w) >= 3 * 13  # nothing is dropped for crossing a stop
    rep = calibrate(w)
    for c in ("forward", "reverse", "direction_change"):
        r = rep["rmse_held_out"]["by_direction"][c]
        assert r["windows"] >= 1 and r["tractor_pos_m"] < .05 and r["trailer_pos_m"] < .05
    assert {"forward", "reverse"} <= set(rep["fit_by_direction"])
    for k in ("forward", "reverse"):
        assert rep["fit_by_direction"][k]["params"]["L2"] == pytest.approx(12, abs=.2)
