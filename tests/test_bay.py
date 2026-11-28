"""deploy.bay: rectangle fit, spec building, training-distribution verdict, from-log and interactive capture."""
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from ats_bridge.geometry import local_to_world
from ats_bridge.recorder import attempt_meta, write
from ats_bridge.scorer import load_scenario, to_local
from deploy import bay
from deploy.fake_ats import FakeATS

ROOT = Path(__file__).resolve().parents[1]
BASE = load_scenario(ROOT / "scenarios/alley_dock_v1_vnl56.yaml")
RIG = {"L1": 5.633, "hitch_offset": 0.272, "L2": 11.065}
O, PSI, W, D = np.array([1700.0, 2400.0]), 0.7, 4.0, 19.0


@pytest.fixture(scope="module")
def ref():
    return bay.training_reference()


def quiet(*_, **__):
    pass


def corners(o=O, psi=PSI, w=W, d=D):
    i, r = bay.fwd(psi), bay.right(psi)
    return [("entrance", o - r * w / 2), ("entrance", o + r * w / 2), ("back", o + i * d + r * w / 2),
            ("back", o + i * d - r * w / 2)]


def marks(pts, noise=0.0, seed=0):
    g = np.random.default_rng(seed)
    return [bay.Mark(role, "centre", 0.0, *(p + g.normal(0, noise, 2)), (0, 0, 0, 0), 0.0) for role, p in pts]


def test_fit_corners_any_order_and_centreline():
    pts = corners()
    for order in ([0, 1, 2, 3], [1, 0, 3, 2], [3, 1, 2, 0]):
        f = bay.fit_bay(marks([pts[k] for k in order], noise=0.03, seed=sum(order)))
        assert np.allclose(f["opening_world"], O, atol=0.06) and abs(bay.wrap(f["into_yaw_world"] - PSI)) < 0.01
        assert abs(f["width"] - W) < 0.08 and abs(f["depth"] - D) < 0.08 and 0 < f["residual_rms_m"] < 0.06
    exact = bay.fit_bay(marks(pts))
    assert exact["residual_max_m"] < 1e-6
    c = bay.fit_bay(marks([("entrance", O), ("back", O + bay.fwd(PSI) * D)]), "centreline", width=3.9)
    assert np.allclose(c["opening_world"], O) and c["width"] == 3.9 and abs(c["depth"] - D) < 1e-6
    with pytest.raises(bay.BayError):
        bay.fit_bay(marks(pts[:2]))
    with pytest.raises(bay.BayError):
        bay.fit_bay(marks([pts[0], pts[2]]))  # one entrance + one back corner: width undetermined


def test_spec_maps_box_onto_bay_and_scales_geometry(ref):
    spec, res = bay.build(BASE, marks(corners()), "corners", None, "t", reference=ref, show=quiet)
    o = spec["world_origin"]
    origin = (o["x"], o["z"], o["yaw"])
    assert np.allclose(local_to_world(*origin, *spec["box"]["opening_center"]), O, atol=1e-6)
    assert spec["box"]["width"] == W and spec["box"]["depth"] == D
    assert spec["checkpoints"]["C3"]["min_depth"] == pytest.approx(D - 1.5)
    assert spec["rig"] == BASE["rig"] and spec["start"] == BASE["start"]  # calibrated rig, training start
    # cones on the painted side lines, at the base's depth fractions
    for (u, d), (u0, d0) in zip((bay.box_frame(spec["box"], *c) for c in spec["cones"]["positions"]),
                                (bay.box_frame(BASE["box"], *c) for c in BASE["cones"]["positions"])):
        assert abs(u) == pytest.approx(W / 2) and d == pytest.approx(d0 * D / 18.0, abs=1e-3)
    # world copies agree with the scenario frame; the back corners are where they were marked
    back = [p for r, p in corners() if r == "back"]
    wc = spec["bay"]["box_world"]["corners"]
    assert min(math.dist(wc[2], b) for b in back) < 1e-3 and min(math.dist(wc[3], b) for b in back) < 1e-3
    x, z = to_local(*origin, *spec["bay"]["checkpoints_world"]["C0"]["tractor_rear_axle"])
    assert (x, z) == pytest.approx(tuple(BASE["start"]["tractor_rear_axle"]), abs=1e-2)
    assert res["verdict"] == "expert should transfer" and spec["bay"]["transfer"]["verdict"] == res["verdict"]
    assert yaml.safe_load(yaml.safe_dump(spec)) == spec  # plain YAML types only
    # the scorer's box frame sees the trailer rear the way lofisim does
    from ats_bridge.scorer import Scorer
    sc = Scorer(spec, None)
    lx, depth = sc.in_box(*to_local(*origin, *(O + bay.fwd(PSI) * 5.0)))
    assert lx == pytest.approx(0, abs=1e-6) and depth == pytest.approx(5.0)


def approach(pose_box, ref, mode="corners"):
    """Spec with C0 = a truck pose given in the bay frame (u right, depth past the opening, heading rel to axis)."""
    u, d, rel = pose_box
    p = O + u * bay.right(PSI) + d * bay.fwd(PSI)
    s = bay.Mark("start", "centre", 0.0, *p, (*p, bay.wrap(PSI + rel), 0.0), 0.0)
    return bay.build(BASE, marks(corners()) + [s], mode, None, "t", reference=ref, show=quiet)


def test_verdicts(ref):
    spec, res = approach((32.0, -21.0, -math.pi / 2), ref)  # the training start, marked by hand
    assert res["ok"] and res["bay_angle_deg"] == pytest.approx(90.0, abs=0.01)
    assert spec["bay"]["checkpoints_world"]["C0"]["source"] == "approach mark"
    _, res = approach((32.6, -21.4, -math.pi / 2 + 0.02), ref)
    assert res["verdict"] == "expert should transfer"
    _, res = approach((-32.0, -21.0, math.pi / 2), ref)  # mirrored: box on the blind side
    assert res["verdict"] == "needs retraining for this layout"
    assert any("box side" in c for c in res["outside"])
    _, res = approach((20.0, -30.0, -math.pi / 4), ref)  # a 45 degree approach
    assert res["verdict"] == "needs retraining for this layout" and abs(res["bay_angle_deg"]) < 50
    narrow = marks(corners(w=2.9))
    _, res = bay.build(BASE, narrow, "corners", None, "t", reference=ref, show=quiet)
    assert "box width (m)" in res["outside"]
    # the anchored virtual dock in use today is the training layout
    v = load_scenario(ROOT / "scenarios/alley_dock_v1_vnl56_virtual_20261126_113924.yaml")
    assert bay.transfer_check(v, ref)["verdict"] == "expert should transfer"
    assert bay.main(["check", str(ROOT / "scenarios/alley_dock_v1_vnl56_virtual_20261126_113924.yaml")],
                    show=quiet) == 0


def rig_pose_for_rear(p, yaw):
    """Tractor rear-axle pose (hitch 0) that puts the trailer rear centre at p (fake ATS geometry)."""
    back = RIG["hitch_offset"] - RIG["L2"] - BASE["rig"]["trailer"]["rear_overhang"]
    q = np.asarray(p) - bay.fwd(yaw) * back
    return float(q[0]), float(q[1])


def fake_messages(poses):
    """hello, configs and one frame per (x, z, yaw) pose; frame k at game time k * 10 s."""
    msgs = []
    for k, (x, z, yaw) in enumerate(poses):
        w = FakeATS(x=x, z=z, yaw=yaw, **RIG)
        got = []
        orig = w.tel.feed
        w.tel.feed = lambda m, got=got, orig=orig: (got.append(m), orig(m))
        w.frame()
        f = got[-1]
        f["paused_sim_us"] = f["sim_us"] = int(k * 10e6)
        if k == 0:
            msgs += [{"t": "hello", "game_name": "Fake ATS 1.62.2.2s", "plugin_version": "fake"},
                     *FakeATS.configs(RIG["L1"], RIG["hitch_offset"], RIG["L2"])]
        msgs.append(f)
    return msgs


def bay_poses():
    yaw = bay.wrap(PSI + math.pi)  # trailer reversed into the bay
    poses = [(*rig_pose_for_rear(p, yaw), yaw) for _, p in corners()]
    start = O + 32.0 * bay.right(PSI) - 21.0 * bay.fwd(PSI)
    return poses + [(float(start[0]), float(start[1]), bay.wrap(PSI - math.pi / 2))]


def write_log(path, msgs, marks_meta=None):
    from ats_bridge.recorder import flatten
    rows = [flatten(m) for m in msgs if m["t"] == "frame"]
    configs = {m["id"]: m["attrs"] for m in msgs if m["t"] == "config"}
    meta = attempt_meta({}, device="test", **({"marks": marks_meta} if marks_meta else {}))
    write(path, rows, {}, configs, [], meta)


def test_from_log_cli(tmp_path, ref):
    log = tmp_path / "bay.parquet"
    write_log(log, fake_messages(bay_poses()))
    out = tmp_path / "sc"
    assert bay.main(["from-log", str(log), "--mark", "0:e", "--mark", "10:e", "--mark", "20:b", "--mark", "30:b",
                     "--mark", "40:s", "--out", str(out), "--stamp", "x"], show=quiet) == 0
    spec = load_scenario(out / "alley_dock_v1_vnl56_bay_x.yaml")
    f = spec["bay"]["fit"]
    assert np.allclose(f["opening_world"], O, atol=1e-3) and f["width"] == pytest.approx(W, abs=1e-3)
    assert f["depth"] == pytest.approx(D, abs=1e-3) and f["residual_max_m"] < 1e-3
    assert spec["start"]["tractor_rear_axle"] == pytest.approx([32.0, 21.0], abs=1e-3)
    assert spec["bay"]["transfer"]["verdict"] == "expert should transfer"
    assert len(spec["bay"]["marks"]) == 5
    # marks stored in the log metadata (what `capture` writes) are used when --mark is not given
    log2 = tmp_path / "bay2.parquet"
    write_log(log2, fake_messages(bay_poses()), [{"t": 10.0 * k, "role": r, "point": "centre"} for k, r in
                                                 enumerate(["entrance", "entrance", "back", "back", "start"])])
    assert bay.main(["from-log", str(log2), "--out", str(out), "--stamp", "y"], show=quiet) == 0
    assert bay.main(["from-log", str(log2), "--out", str(out), "--stamp", "y"], show=quiet) == 2  # no overwrite


def test_livemap_reads_bay_spec(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ats_bridge import livemap
    log = tmp_path / "bay.parquet"
    msgs = fake_messages(bay_poses())
    write_log(log, msgs)
    bay.main(["from-log", str(log), "--mark", "0:e", "--mark", "10:e", "--mark", "20:b", "--mark", "30:b",
              "--out", str(tmp_path), "--stamp", "m"], show=quiet)
    spec = livemap.load_scenario(tmp_path / "alley_dock_v1_vnl56_bay_m.yaml")
    st = livemap.State(spec, "recover")
    for m in msgs:
        st.feed(m)
    assert st.status == "ok" and st.scorer is not None and st.scorer.frames > 0
    fig, ax = plt.subplots()
    livemap.draw_static(ax, spec)
    plt.close(fig)


class FakeLive:
    def __init__(self, msgs):
        from ats_bridge.recorder import flatten
        self.configs = {m["id"]: m["attrs"] for m in msgs if m["t"] == "config"}
        self.frames = [flatten(m) for m in msgs if m["t"] == "frame"]
        self.k, self.rows, self.hello = 0, [], {}

    def snapshot(self):
        return self.frames[self.k], self.configs, self.frames[0]


def test_interactive_capture(tmp_path, ref):
    live = FakeLive(fake_messages(bay_poses()))
    script = iter([("", 0), ("x", 0), ("", 1), ("u", 1), ("", 1), ("", 2), ("l", 2), ("b", 3), ("s", 4), ("", 4)])

    def ask(_prompt):
        cmd, k = next(script)
        live.k = k
        return cmd
    path = bay.capture(BASE, "corners", None, tmp_path, "i", live, ask, quiet, log_dir=None, reference=ref)
    spec = load_scenario(path)
    assert spec["bay"]["fit"]["n_marks"] == 4 and abs(spec["box"]["width"] - W) < 1e-3
    assert [m["role"] for m in spec["bay"]["marks"]] == ["entrance", "entrance", "back", "back", "start"]
    moving = FakeLive(fake_messages(bay_poses()))
    moving.frames[0]["truck.speed"] = 1.0
    out = []
    moving_ask = iter(["", "q"])
    assert bay.capture(BASE, "corners", None, tmp_path, "j", moving, lambda _: next(moving_ask), out.append,
                       log_dir=None, reference=ref) is None
    assert any("stop first" in s for s in out)


def test_sim_check_runs_on_bay_spec(tmp_path, ref):
    from rl.expert import evaluate
    spec, _ = bay.build(BASE, marks(corners()), "corners", None, "e", reference=ref, show=quiet)
    p = bay.write_spec(spec, tmp_path)
    res = evaluate.main(["--scenario", str(p), "--expert", "planner", "--n", "4", "--seed", "3"])
    assert res["args"]["rig"] == "scenario" and res["all"]["n"] == 4 and 0 <= res["all"]["success"] <= 1
    r = evaluate.scenario_ranges(p)
    assert r.L1 == (5.633, 5.633) and r.L2 == (11.065, 11.065)
