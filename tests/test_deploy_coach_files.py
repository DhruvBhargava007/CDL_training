"""deploy.coach with exported coach files: v1/v2 (obs + theta) and v3 (obs + theta + human_steer)."""
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from deploy import coach

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "scenarios/alley_dock_v1.yaml"


def make_coach(tmp_path, learner_obs):
    pytest.importorskip("lofisim")
    from rl.adapter import DockAdapter
    from rl.coach.env import CoachEnv
    from rl.export import export, load_expert_batched
    from rl.ppo import PPO, PPOConfig
    ad = DockAdapter(8, rigs=True, speed="skill")
    PPO(ad, PPOConfig(actor_hidden=(16,), critic_hidden=(8,))).save(tmp_path / "e.pt", role="expert", env="dock")
    export(tmp_path / "e.pt", tmp_path / "e.ts", "expert")
    env = CoachEnv(ad, load_expert_batched(tmp_path / "e.ts"), learner_obs=learner_obs, expert_obs=True,
                   end_on_theta_change=False)
    p = PPO(env, PPOConfig(actor_hidden=(16,), critic_hidden=(8,)))
    with torch.no_grad():  # make the output depend visibly on every input
        p.ac.actor[-1].weight.normal_(0, 0.05)
    p.save(tmp_path / "c.pt", role="coach", env="dock", expert=str(tmp_path / "e.ts"), expert_obs=True,
           learner_obs=learner_obs)
    path = tmp_path / ("c3.ts" if learner_obs else "c2.ts")
    export(tmp_path / "c.pt", path, "coach")
    return path, ad.reset()


def test_lam_source_feeds_human_only_to_v3(tmp_path):
    from rl.export import Coach, obs_dict
    for v3 in (False, True):
        path, obs = make_coach(tmp_path, v3)
        c = Coach(path)
        assert c.needs_human == v3
        f = coach.lam_source(SimpleNamespace(coach=str(path), theta_estimate=0.4, lam=0.5))
        d = obs_dict(obs[0])
        lams = [f(d, h, 0.0, 1, 1) for h in (-0.8, 0.0, 0.8)]
        assert all(0 <= x <= 1 for x in lams)
        if v3:
            assert lams == [pytest.approx(c(d, 0.4, h)) for h in (-0.8, 0.0, 0.8)] and len(set(lams)) > 1
        else:
            assert lams[0] == lams[1] == lams[2] == pytest.approx(c(d, 0.4))


def test_coach_run_with_v3_file(tmp_path):
    path, _ = make_coach(tmp_path, True)
    out = tmp_path / "out"
    args = ["--scenario", str(BASE), "--sim", "--yard-confirmed", "--out", str(out), "--theta", "0.9",
            "--coach", str(path), "--theta-estimate", "0.3"]
    assert coach.main(args, show=lambda *_: None) == 0
    import json
    (d,) = out.glob("coach_*")
    assert json.loads((d / "summary.json").read_text())["coach"] == str(path)


def test_shipped_coach_files_still_load():
    from rl.export import EXPERT_KEYS, Coach
    for name in ("coach.ts", "coach_v2.ts", "coach_v3.ts"):
        p = ROOT / "data/models/deploy" / name
        if not p.exists():
            continue
        c = Coach(p)
        probe = {k: 0.1 for k in EXPERT_KEYS}
        lam = c(probe, 0.5, 0.0) if c.needs_human else c(probe, 0.5)
        assert 0 <= lam <= 1 and c.needs_human == (name == "coach_v3.ts")
