"""One small simulated pilot session (study.pilot --sim on deploy.fake_ats), shared by test_pilot and test_fit_logs."""
import functools
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VIRTUAL = ROOT / "scenarios/alley_dock_v1_vnl56_virtual_20261126_113924.yaml"
EXPERT = ROOT / "data/models/deploy/expert.ts"
THETA = 0.5


@functools.lru_cache(maxsize=1)
def sim_session():
    """(session dir, pilot return code). Same sim-learner skill in every block, so the truth is LearnerParams() at
    THETA. Uses the exported expert when present, else lofisim's planner."""
    from study import pilot
    out = Path(tempfile.mkdtemp(prefix="cdl_pilot_test_"))
    expert = str(EXPERT) if EXPERT.exists() else "planner"
    code = pilot.main(["--participant", "P900", "--scenario", str(VIRTUAL), "--sim", "--pre", "1", "--coached", "1",
                       "--post", "1", "--sim-theta", str(THETA), "--expert", expert, "--out", str(out),
                       "--rules", "recover"], show=lambda *a, **k: None)
    (sdir,) = (out / "P900").glob("pilot_*")
    return sdir, code, expert
