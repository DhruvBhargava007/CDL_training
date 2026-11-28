"""rl.learner.fit on human-format logs: replayed expert observations, per-direction noise, segment stats."""
import json

import pytest
import torch

from rl.learner import fit
from rl.learner.model import LearnerParams, NoiseParams
from tests.pilot_util import EXPERT, THETA, sim_session


def test_control_rows_changes_and_saturated_repeats():
    rows, us = [], 0
    vals = [0.1, 0.2, 1.0, 1.0, 1.0, 0.5]  # the 1.0 repeats: saturated expert, still a control step each time
    for v in vals:
        for _ in range(6):  # 60 Hz rows, a control step every 6
            rows.append({"paused_sim_us": us, "cmd.expert": v, "phase": "attempt"})
            us += 16667
    ks = fit.control_rows(rows)
    assert len(ks) == len(vals)
    assert ks[:3] == [0, 6, 12] and all(abs(k - 6 * i) <= 1 for i, k in enumerate(ks))
    rows[20]["phase"] = "reposition"
    assert 20 not in fit.control_rows(rows)
    grid = fit.control_rows([{"paused_sim_us": i * 16667} for i in range(61)])  # no cmd.expert: 10 Hz grid
    assert len(grid) == 11


def test_segment_stats_and_noise_param_mapping():
    r1 = {"attempt": 1, "checkpoints": [{"id": "C0", "t": 0}, {"id": "C1", "t": 20}, {"id": "C2", "t": 50},
                                        {"id": "C3", "t": 70}],
          "rescue_events": [{"to": "C1"}], "penalties": [{"reason": "pull_up", "after": "C1"}]}
    r2 = {"attempt": 2, "checkpoints": [{"id": "C0", "t": 0}, {"id": "C1", "t": 30}], "rescue_events": [],
          "penalties": []}
    s, rows = fit.segment_stats([("pre", r1), ("post", r2)])
    assert s["C0-C1"]["all"]["reached"] == 2 and s["C0-C1"]["all"]["time_mean_s"] == 25
    c12 = s["C1-C2"]["all"]
    assert (c12["entered"], c12["reached"], c12["clean"], c12["rescues"], c12["tries"]) == (2, 1, 0, 1, 3)
    assert s["C1-C2"]["pre"]["pull_ups_mean"] == 1 and s["C2-C3"]["all"]["entered"] == 1
    assert len(rows) == 5
    d = NoiseParams()
    eff = {"sigma": 0.4, "p_wrong": 0.2, "tau_noise": 0.5, "tau_wrong": 1.0}
    assert fit.to_noise_params(eff, 0.0, d)["sigma_novice"] == pytest.approx(0.4)
    n = fit.to_noise_params(eff, 0.5, d)
    q = NoiseParams(**n)
    assert float(q.sigma(torch.tensor(0.5))) == pytest.approx(0.4) and float(q.p_wrong(torch.tensor(0.5))) == \
        pytest.approx(0.2)


def test_fit_recovers_sim_learner_from_pilot_logs(tmp_path):
    # the replay check needs a stateless (obs -> steer) expert; the planner fallback keeps internal state
    if not EXPERT.exists():
        pytest.skip("needs data/models/deploy/expert.ts (not in git)")
    sdir, code, expert = sim_session()
    assert code == 0
    out = tmp_path / "fit.json"
    res = fit.main([str(sdir / "manifest.json"), "--theta", str(THETA), "--expert", expert, "--out", str(out),
                    "--steps", "200"], show=lambda *a: None)
    assert json.loads(out.read_text())["n_attempts"] == 3
    # observations rebuilt from telemetry reproduce the expert the runner logged
    rep = res["expert_replay_vs_logged"]
    assert rep["n"] > 500 and rep["mean_abs"] < 0.01 and rep["frac_gt_0.05"] < 0.01
    truth = LearnerParams().rev
    th = torch.tensor(THETA)
    e = res["rev"]["effective"]
    assert res["rev"]["n_windows"] >= 20
    assert abs(e["sigma"] - float(truth.sigma(th))) < 0.08
    assert abs(e["p_wrong"] - float(truth.p_wrong(th))) < 0.08
    assert abs(e["tau_noise"] - truth.tau_noise) < 0.35
    npar = res["rev"]["noise_params"]
    assert set(npar) == set(vars(NoiseParams()))
    assert abs(npar["sigma_novice"] - truth.sigma_novice) < 0.2
    assert set(res["by_block"]) == {"pre", "coached", "post"}
    assert set(res["segments"]) == {"C0-C1", "C1-C2", "C2-C3"} or "C0-C1" in res["segments"]
    assert res["segments"]["C0-C1"]["all"]["entered"] == 3


def test_fit_from_parquet_dir_and_block_filter(tmp_path):
    sdir, _, expert = sim_session()
    res = fit.fit_logs([str(sdir / "pre")], expert=expert, steps=30, per_block=False, show=lambda *a: None)
    assert res["n_attempts"] == 1 and res["attempts"][0]["block"] is None  # scenario found from the log name
    res = fit.fit_logs([str(sdir / "manifest.json")], expert=expert, blocks=["post"], steps=30, per_block=False,
                       show=lambda *a: None)
    assert [a["block"] for a in res["attempts"]] == ["post"]
