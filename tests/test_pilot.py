import json
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from study import pilot
from tests.pilot_util import VIRTUAL, sim_session


def quiet(*_, **__):
    pass


def test_sim_session_manifest_and_logs():
    sdir, code, _ = sim_session()
    assert code == 0
    m = json.loads((sdir / "manifest.json").read_text())
    assert m["participant"] == "P900" and m["sim"] and m["scenario"]["name"] == VIRTUAL.stem
    assert [b["block"] for b in m["blocks"]] == ["pre", "coached", "post"]
    assert all(b["status"] == "done" for b in m["blocks"])
    assert [(a["block"], a["attempt"], a["index"]) for a in m["attempts"]] == [("pre", 1, 1), ("coached", 1, 2),
                                                                             ("post", 1, 3)]
    for a in m["attempts"]:
        assert (sdir / a["parquet"]).exists() and (sdir / a["json"]).exists()
        assert a["outcome"] in ("success", "timeout", "hard_stop") and a["score"] is not None
    # pre / post: lam 0 (pure human); coached: rbf
    pre = pq.read_table(sdir / m["attempts"][0]["parquet"], columns=["cmd.lam", "cmd.expert", "cmd.human"]).to_pylist()
    assert {r["cmd.lam"] for r in pre if r["cmd.lam"] is not None} == {0.0}
    assert any(r["cmd.expert"] for r in pre)  # the expert is still computed and logged
    co = pq.read_table(sdir / m["attempts"][1]["parquet"], columns=["cmd.lam"]).to_pylist()
    assert max(r["cmd.lam"] or 0 for r in co) == pytest.approx(0.8)
    assert set(m["summary"]) >= {"pre", "coached", "post", "post_minus_pre"}
    assert "--rules" in m["passthrough"] and "--lam" in m["blocks"][0]["argv"]
    assert "P900" not in json.dumps(m["rig"])  # sanity: nothing personal beyond the code


_n = [0]


class Stub:
    """Fake deploy.coach.main: writes a summary like the real one."""

    def __init__(self, code=0):
        self.calls, self.code = [], code

    def __call__(self, argv, show=print):
        self.calls.append(argv)
        _n[0] += 1
        out = Path(argv[argv.index("--out") + 1]) / f"coach_20260101_{_n[0]:06d}"
        out.mkdir(parents=True)
        n = int(argv[argv.index("--attempts") + 1])
        res = [{"outcome": "success", "time_s": 50.0 + i, "pull_ups": 1, "encroachments": 0, "rescues": 0,
                "score": {"total": 1.0, "penalties": 1}, "final": {"lateral_m": 0.1, "heading_rad": 0.0}}
               for i in range(n)]
        (out / "summary.json").write_text(json.dumps({"results": res}))
        return self.code


def test_block_args_passthrough_coach_and_resume(tmp_path):
    stub = Stub()
    args = ["--participant", "P001", "--scenario", str(VIRTUAL), "--yard-confirmed", "--no-consent",
            "--pre", "2", "--coached", "3", "--post", "1", "--coach", "data/models/deploy/coach.ts",
            "--out", str(tmp_path), "--rules", "recover", "--theta-estimate", "0.4"]
    assert pilot.main(args, show=quiet, ask=lambda *_: "", run_block=stub) == 0
    pre, co, post = stub.calls
    assert post[post.index("--lam") + 1] == "0"
    assert pre[pre.index("--lam") + 1] == "0" and "--coach" not in pre
    assert co[co.index("--coach") + 1] == "data/models/deploy/coach.ts"
    assert all(c[c.index("--human") + 1] == "keys" and c[c.index("--direction") + 1] == "keys"
               and c[c.index("--keys") + 1] == "left,right,up,down" and "--sim" not in c and "--theta" not in c
               and c[-4:] == ["--rules", "recover", "--theta-estimate", "0.4"] for c in stub.calls)
    assert [int(c[c.index("--attempts") + 1]) for c in stub.calls] == [2, 3, 1]
    (sdir,) = (tmp_path / "P001").glob("pilot_*")
    m = json.loads((sdir / "manifest.json").read_text())
    assert len(m["attempts"]) == 6 and m["consent"]["skipped"].startswith("self-pilot")
    assert m["summary"]["post_minus_pre"]["time_s_mean"] == pytest.approx(-0.5)
    # resume: nothing left to do
    stub2 = Stub()
    assert pilot.main(args + ["--resume", str(sdir)], show=quiet, ask=lambda *_: "", run_block=stub2) == 0
    assert stub2.calls == []
    # a constant lam for the coached block
    assert pilot.coach_args("0.5") == ["--lam", "0.5"] and pilot.coach_args("rbf") == ["--coach", "rbf"]


def test_interrupted_block_is_incomplete_and_resumable(tmp_path):
    args = ["--participant", "P002", "--scenario", str(VIRTUAL), "--sim", "--out", str(tmp_path)]
    assert pilot.main(args, show=quiet, run_block=Stub(code=2)) == 2
    (sdir,) = (tmp_path / "P002").glob("pilot_*")
    m = json.loads((sdir / "manifest.json").read_text())
    assert [b["status"] for b in m["blocks"]] == ["incomplete"]
    stub = Stub()
    assert pilot.main(args + ["--resume", str(sdir)], show=quiet, run_block=stub) == 0
    assert len(stub.calls) == 3  # pre again, then coached and post
    c = stub.calls[0]
    assert "--sim" in c and c[c.index("--human") + 1] == "sim" and c[c.index("--direction") + 1] == "auto"


def test_refusals(tmp_path):
    base = ["--scenario", str(VIRTUAL), "--sim", "--out", str(tmp_path)]
    with pytest.raises(SystemExit):
        pilot.main(["--participant", "Jane Doe", *base], show=quiet, run_block=Stub())
    with pytest.raises(SystemExit):  # unanchored spec
        pilot.main(["--participant", "P001", "--scenario", "scenarios/alley_dock_v1_vnl56.yaml", "--sim"],
                   show=quiet, run_block=Stub())
    for own in (["--attempts", "4"], ["--theta", "0.2"]):  # options owned by the pilot runner
        with pytest.raises(SystemExit):
            pilot.main(["--participant", "P001", *base, *own], show=quiet, run_block=Stub())
    with pytest.raises(SystemExit):  # real run without the yard confirmation
        pilot.main(["--participant", "P001", "--scenario", str(VIRTUAL)], show=quiet, run_block=Stub())
    # consent declined: nothing recorded
    out = tmp_path / "declined"
    r = pilot.main(["--participant", "P003", "--scenario", str(VIRTUAL), "--yard-confirmed", "--out", str(out)],
                   show=quiet, ask=lambda *_: "no", run_block=Stub())
    assert r == 1 and not out.exists()


class Lever:
    """Stands in for the learner's up/down keys (deploy.coach KeysDirection interface): a competent lever, lofisim's
    HumanSpeed rule on its own copy of the scenario state."""

    def __init__(self, spec):
        from deploy.dock import DockObs
        self.ctx = DockObs(spec, {})
        self.calls, self.last = 0, 0

    def reset(self):
        self.ctx.reset(True)
        self.calls = (self.calls // 6 + 1) * 6  # decide on the next call

    def want(self, st, auto=0):
        class P:  # scorer stand-in: only t and passed are read
            t, passed = 0.0, 0
        self.calls += 1
        if self.calls % 6 == 1:  # 10 Hz, like the control loop
            self.ctx.update(st, P)
            self.last = self.ctx.want()
        return self.last


def test_sim_dry_run_with_key_direction(tmp_path):
    from ats_bridge.scorer import load_scenario
    from deploy import coach
    levers = []

    def run_block(argv, show=print):
        assert argv[argv.index("--direction") + 1] == "keys"
        levers.append(Lever(load_scenario(VIRTUAL)))
        return coach.main(argv, show=show, direction=levers[-1])
    args = ["--participant", "P004", "--scenario", str(VIRTUAL), "--sim", "--direction", "keys", "--pre", "0",
            "--coached", "1", "--coach", "1.0", "--post", "0", "--sim-theta", "0.9", "--expert", "planner",
            "--out", str(tmp_path)]
    assert pilot.main(args, show=quiet, run_block=run_block) == 0
    (sdir,) = (tmp_path / "P004").glob("pilot_*")
    m = json.loads((sdir / "manifest.json").read_text())
    assert m["direction"] == "keys" and m["blocks"][0]["direction"] == "keys" and len(m["attempts"]) == 1
    assert levers[0].calls > 100 and m["attempts"][0]["outcome"] == "success"
    t = pq.read_table(sdir / m["attempts"][0]["parquet"], columns=["cmd.want", "truck.speed"]).to_pylist()
    assert min(r["cmd.want"] for r in t if r["cmd.want"] is not None) == -1 and min(r["truck.speed"] for r in t) < -0.5  # the lever reversed
