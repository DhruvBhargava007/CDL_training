"""Slot-layout generator (lofisim.slots), multi-layout env (lofisim.multi) and its rl adapter."""
import copy
import math
import random

import pytest
import torch

from lofisim import DockEnv
from lofisim import kinematics as K
from lofisim import scenario as S
from lofisim.multi import LAYOUT_OBS, LayoutPool, MultiDockEnv, in_polygon_b, outside_yard_b, static_features
from lofisim.slots import (
    BASE,
    LayoutDist,
    base_spec,
    build_spec,
    canonical_spec,
    family,
    sample_params,
    sample_spec,
    scenario_from_spec,
    setup_pose,
)

SPECS = [sample_spec(random.Random(s)) for s in range(40)]


# ---- generator
def test_setup_pose_reproduces_trained_start():
    b = base_spec()
    x, z, yaw, hitch = setup_pose(b, side=1, alpha=math.pi / 2)
    st = b["start"]
    assert x == pytest.approx(st["tractor_rear_axle"][0], abs=0.01)
    assert z == pytest.approx(st["tractor_rear_axle"][1], abs=1e-6)
    assert yaw == pytest.approx(st["tractor_yaw"], abs=1e-9) and hitch == 0.0
    # side and angle are read from the spec's start when it has no layout section
    assert setup_pose(b) == pytest.approx((x, z, yaw, hitch))


def test_setup_pose_mirror_and_frame_invariance():
    lp = sample_params(random.Random(3), LayoutDist(p_square=1.0, p_blind=0.0))
    d = build_spec(lp)
    lp_b = dict(lp, side="blind")
    bl = build_spec(lp_b)
    cd, cb = canonical_spec(d)["start"], canonical_spec(bl)["start"]
    assert cd["tractor_rear_axle"][0] == pytest.approx(-cb["tractor_rear_axle"][0], abs=1e-4)
    assert cd["tractor_rear_axle"][1] == pytest.approx(cb["tractor_rear_axle"][1], abs=1e-4)
    assert cd["tractor_yaw"] == pytest.approx(-cb["tractor_yaw"], abs=1e-6)
    # the world placement does not change the canonical layout
    w2 = build_spec(dict(lp, world=[10.0, -5.0, 1.0]))
    c1, c2 = canonical_spec(d), canonical_spec(w2)
    assert c1["start"]["tractor_rear_axle"] == pytest.approx(c2["start"]["tractor_rear_axle"], abs=1e-4)
    assert torch.allclose(torch.tensor(c1["yard"]["polygon"]), torch.tensor(c2["yard"]["polygon"]), atol=1e-3)


@pytest.mark.parametrize("i", range(len(SPECS)))
def test_generated_spec_valid(i):
    sp = SPECS[i]
    lay = sp["layout"]
    assert 3.3 <= sp["box"]["width"] <= 7.6 and 15.0 <= sp["box"]["depth"] <= 30.0
    assert lay["angle_deg"] == 90.0 or 45.0 <= lay["angle_deg"] <= 75.0
    sc = scenario_from_spec(sp)  # loads through lofisim.scenario
    assert sc.box_width == sp["box"]["width"]
    # the start rig is inside the yard, clear of cones, obstacles and box lines, and in front of the box
    x, z = sp["start"]["tractor_rear_axle"]
    st = torch.tensor([[x, z, sp["start"]["tractor_yaw"], 0.0, 0.0, 0.0]])
    p = K.ParamRanges.nominal(sp["rig"]).sample(1, "cpu")
    rects = sc.rects(st, p)
    assert not bool(S.encroachment(sc, rects)[0])
    assert float(sc.trailer_errors(st, p)["depth"][0]) < -5
    # the box (grown a little) is inside the yard and clear of the neighbours
    w, D = sc.box_width / 2, sc.box_depth
    box = torch.tensor([[*(sc.box_center + D / 2 * sc.into).tolist(), sc.into_yaw, D / 2, w]])
    assert bool(S.in_polygon(S.corners(box)[0], sc.polygon).all())
    if sc.has_obstacles:
        assert float(S.obstacle_clearance(sc, box[None])[0]) > 0
    # set-up pose is a pure function of the layout
    assert setup_pose(sp) == pytest.approx((x, z, sp["start"]["tractor_yaw"], 0.0), abs=1e-6)
    # C3 tolerance fits the slot
    c3 = sp["checkpoints"]["C3"]
    assert c3["min_depth"] == pytest.approx(D - 1.5) and 0.1 <= c3["max_lateral"] <= 0.25
    f = family(sp)
    assert set(f) == {"angle", "side", "width", "neighbours"}


def test_distribution_covers_families():
    fams = [family(s) for s in (sample_spec(random.Random(100 + i)) for i in range(200))]
    for key, vals in (("angle", {"90", "angled"}), ("side", {"driver", "blind"}),
                      ("width", {"narrow", "standard", "wide"}), ("neighbours", {"none", "one", "both"})):
        assert {f[key] for f in fams} == vals


def test_static_features_trained_layout():
    f = static_features(canonical_spec(base_spec()))
    assert f["width"] == 3.7 and f["depth"] == 18.0
    assert f["room_left"] == 6.0 and f["room_right"] == 6.0  # no obstacles; yard edge far away
    assert f["front_room"] == pytest.approx(40.0, abs=0.5)


# ---- multi-layout env
def test_batched_geometry_matches_scenario():
    sp = canonical_spec(SPECS[7])
    sc = scenario_from_spec(sp)
    poly = sc.polygon[None].expand(64, -1, -1)
    pts = torch.rand(64, 5, 2) * 120 - 60
    assert torch.equal(in_polygon_b(pts, poly), S.in_polygon(pts, sc.polygon))
    st = torch.cat([torch.rand(64, 2) * 100 - 50, torch.rand(64, 2) * 6 - 3, torch.zeros(64, 2)], 1)
    p = K.ParamRanges.nominal(sp["rig"]).sample(64, "cpu")
    rects = sc.rects(st, p)
    assert torch.equal(outside_yard_b(rects, poly), S.outside_yard(sc, rects))


def test_single_layout_pool_equals_dockenv():
    """MultiDockEnv with one layout reproduces DockEnv on that spec bit for bit (obs, reward, events)."""
    spec = base_spec()
    n = 64
    a = DockEnv(n, scenario=spec, seed=4, start_noise=(1.0, 0.05, 0.05))
    b = MultiDockEnv(n, LayoutPool([spec]), seed=4, start_noise=(1.0, 0.05, 0.05))
    oa, ob = a.reset(), b.reset()
    assert torch.equal(oa, ob[:, :21])
    g = torch.Generator().manual_seed(0)
    for _ in range(400):
        act = torch.rand(n, 1, generator=g) * 2 - 1
        ra, rb = a.step(act), b.step(act)
        assert torch.equal(ra[0], rb[0][:, :21])
        assert torch.equal(ra[1], rb[1]) and torch.equal(ra[2], rb[2]) and torch.equal(ra[3], rb[3])
        assert torch.equal(ra[4]["encroachments"], rb[4]["encroachments"])


def test_canonical_frame_equals_world_frame():
    """A rotated/translated world spec and its canonical copy give the same observations in DockEnv."""
    sp = copy.deepcopy(SPECS[3])
    n = 16
    a = DockEnv(n, scenario=sp, seed=2)
    b = DockEnv(n, scenario=canonical_spec(sp), seed=2)
    oa, ob = a.reset(), b.reset()
    assert torch.allclose(oa, ob, atol=1e-4)
    for _ in range(100):
        act = torch.full((n, 1), 0.3)
        oa, ob = a.step(act)[0], b.step(act)[0]
    assert torch.allclose(oa, ob, atol=2e-3)


def test_multi_env_per_env_layouts_match_single_envs():
    """Envs of a mixed pool behave like DockEnv on their own spec (no obstacles in DockEnv's obs, so compare the
    base columns that do not depend on obstacles, rewards and terminations, with obstacle-free layouts)."""
    specs = [s for s in SPECS if not s["obstacles"]][:3]
    pool = LayoutPool(specs)
    n = 3
    env = MultiDockEnv(n, pool, seed=0)
    env.set_layouts(torch.arange(n))
    om = env.reset()
    for i, sp in enumerate(specs):
        e = DockEnv(1, scenario=canonical_spec(sp), seed=0)
        e.state = env.state[i:i + 1].clone()
        e.params = K.Params(**{k: getattr(env.params, k)[i:i + 1].clone() for k in env.params.__dataclass_fields__})
        o1 = e._obs()
        assert torch.allclose(o1[0], om[i, :21], atol=1e-5)
        assert float(env.width[i]) == pytest.approx(sp["box"]["width"])
        assert float(env.min_depth[i]) == pytest.approx(sp["checkpoints"]["C3"]["min_depth"])
    assert om.shape == (n, 21 + len(LAYOUT_OBS))


def test_layout_draws_and_obstacle_features():
    specs = [s for s in SPECS if len(s["obstacles"]) == 2][:2] + [base_spec()]
    pool = LayoutPool(specs)
    env = MultiDockEnv(256, pool, seed=1)
    env.layout_weights = torch.tensor([0.0, 1.0, 0.0])
    env.reset()
    assert bool((env.layout == 1).all())
    o = env._obs()
    i = LAYOUT_OBS.index("obstacle_clearance") + 21
    assert bool((o[:, i] == 1.0).all())  # the start pose is > 5 m from the parked neighbours
    p, D = env.params, float(env.depth[0])  # now put the rig straight in the box, between the neighbours
    z = -(D - 0.5) + p.L2 - p.hitch_offset + base_spec()["rig"]["trailer"]["rear_overhang"]
    env.state = torch.stack([torch.zeros_like(z), z, torch.full_like(z, math.pi), torch.zeros_like(z),
                             torch.zeros_like(z), torch.zeros_like(z)], -1)
    o = env._obs()
    assert bool((o[:, i] < 0.5).all())  # neighbours within 2.5 m
    j = LAYOUT_OBS.index("room_left") + 21
    assert float(o[0, j]) < 1.0 and float(o[0, j + 1]) < 1.0  # both neighbours close to the box
    # an encroachment on a neighbour counts: drive straight back from the start into nothing, then check contact
    rects = env.sc.rects(env.state, env.params)
    assert not bool(env.encroachment(rects).any())


def test_adapter_obs_layout_and_old_policy():
    from rl.expert.multi_env import MultiAdapter, old_policy
    pool = LayoutPool(SPECS[:4] + [base_spec()])
    ad = MultiAdapter(32, pool, seed=0, speed="mix")
    obs = ad.reset()
    assert obs.shape == (32, 32)
    assert torch.equal(obs[:, 21:25], torch.stack([ad.env.params.L1, ad.env.params.hitch_offset, ad.env.params.L2,
                                                     ad.env.params.max_steer], -1))
    seen = []
    pol = old_policy(lambda o: seen.append(o.shape[1]) or torch.zeros(o.shape[0]))
    s = ad.step(pol(obs)[:, None])
    assert seen == [25] and s.obs.shape == (32, 32)


def test_widen_starts_as_old_policy(tmp_path):
    """A 25-key checkpoint widened to 32 keys acts exactly like the original on the first 25 columns."""
    from rl.adapter import DockAdapter
    from rl.expert.multi_env import MultiAdapter
    from rl.expert.train_slots import export_v3, widen
    from rl.ppo import PPO, PPOConfig, load_policy
    from rl.rigs import RigMixture
    old_env = DockAdapter(16, rigs=True, ranges=RigMixture())
    old = PPO(old_env, PPOConfig(seed=0))
    old.ac.norm.update(torch.randn(100, 25) * 3 + 1)
    with torch.no_grad():
        for prm in old.ac.actor.parameters():
            prm.add_(torch.randn_like(prm) * 0.1)
    ck = tmp_path / "old.pt"
    old.save(ck, role="expert")
    ad = MultiAdapter(16, LayoutPool(SPECS[:3] + [base_spec()]), seed=0)
    new = PPO(ad, PPOConfig(seed=0, norm_update=False))
    widen(new, ck, ad, n_steps=4)
    obs = ad.reset()
    assert torch.allclose(new.ac.act(obs), old.ac.act(obs[:, :25]), atol=1e-5)
    new.save(tmp_path / "new.pt", role="expert")
    spec = export_v3(tmp_path / "new.pt", str(tmp_path / "new.ts"))
    assert len(spec["keys"]) == 32 and spec["keys"][25:] == list(LAYOUT_OBS)
    from rl.export import Expert
    e = Expert(str(tmp_path / "new.ts"))
    ac, _ = load_policy(tmp_path / "new.pt")
    row = obs[0]
    assert e(dict(zip(spec["keys"], row.tolist()))) == pytest.approx(float(ac.act(row[None])[0, 0].clamp(-1, 1)),
                                                                     abs=1e-5)


def test_base_path_exists():
    assert BASE.exists()


def test_layout_obs_world_frame_matches_env():
    """LayoutObs on the world-frame spec gives the env's 7 layout columns (deploy derivability)."""
    from lofisim.multi import LayoutObs
    sp = next(s for s in SPECS if s["obstacles"])
    env = MultiDockEnv(8, LayoutPool([sp]), seed=0)
    om = env.reset()
    for _ in range(50):
        om = env.step(torch.full((8, 1), -0.4))[0]
    # the same states in the world frame
    w = scenario_from_spec(sp)
    yaw0 = sp["box"]["into_yaw"]
    x, z = env.state[:, 0], env.state[:, 1]
    u, d = x, -z  # canonical -> box frame
    wx = w.box_center[0] + u * w.right[0] + d * w.into[0]
    wz = w.box_center[1] + u * w.right[1] + d * w.into[1]
    st = env.state.clone()
    st[:, 0], st[:, 1], st[:, 2] = wx, wz, K.wrap(env.state[:, 2] + yaw0)
    lo = LayoutObs(sp)(st, env.params)
    assert torch.allclose(lo, om[:, 21:], atol=2e-3)


def test_map_scenarios_in_pool_and_new_families():
    from rl.expert.multi_env import make_specs, map_specs
    ms = map_specs()
    assert len(ms) == 2 and all("obstacles_world" not in s for s in ms)
    pool = LayoutPool(ms + [base_spec()], max_obstacles=24)
    assert pool.rects.shape[1] <= 24
    f = static_features(canonical_spec(ms[0]))  # academy parking: 7.5 x 29 m marker, bollards ~2.5 m off the lines
    assert f["width"] == pytest.approx(7.505) and f["room_left"] < 4 and f["room_right"] < 4
    assert family(ms[0])["side"] == "blind" and family(ms[1])["side"] == "driver"
    specs = make_specs(300, seed=9, maps=1)
    assert specs[-2]["name"] == ms[0]["name"]
    lay = [s["layout"] for s in specs[1:-2]]
    assert any(s["width"] > 5 for s in lay) and any(s["front_room"] < 12 for s in lay)
    assert any(s["bollards"] for s in lay)
    env = MultiDockEnv(8, pool, seed=0)
    assert env.reset().shape == (8, 28)


def test_policy_from_v3_on_plain_dockadapter(tmp_path):
    """A 32-key expert works through rl.expert.evaluate.policy_from on a 25-key DockAdapter (sweeps, anywhere):
    the layout columns are filled from the scenario and equal the MultiAdapter observation's."""
    from rl.adapter import DockAdapter
    from rl.expert.evaluate import policy_from
    from rl.expert.multi_env import MultiAdapter
    from rl.expert.train_slots import export_v3
    from rl.ppo import PPO, PPOConfig
    sp = next(s for s in SPECS if s["obstacles"])
    ma = MultiAdapter(4, LayoutPool([sp]), seed=0, speed="human")
    ppo = PPO(ma, PPOConfig(seed=0))
    with torch.no_grad():
        for prm in ppo.ac.actor.parameters():
            prm.add_(torch.randn_like(prm) * 0.1)
    ppo.save(tmp_path / "v3.pt", role="expert")
    export_v3(tmp_path / "v3.pt", str(tmp_path / "expert_v3.ts"))
    pol = policy_from(str(tmp_path / "expert_v3.ts"))
    da = DockAdapter(4, rigs=True, speed="human", scenario=canonical_spec(sp), seed=0)
    od, om = da.reset(), ma.reset()
    da.env.state, da.env.params = ma.env.state.clone(), ma.env.params
    od = da._cat(da.env._obs())
    assert torch.allclose(pol(da, od), pol(ma, om), atol=1e-4)


def test_fit_setup_pose_default_and_tight_yard():
    from lofisim.slots import default_lead_in, fit_setup_pose
    pose, (R, L) = fit_setup_pose(base_spec())
    assert (R, L) == (None, None) and pose == pytest.approx(setup_pose(base_spec()))
    assert default_lead_in(math.pi / 2) == pytest.approx(-0.2) and default_lead_in(math.radians(60)) == 5.0
    sp = base_spec()  # yard edge 5 m past the lane (as the Council Bluffs warehouse): the default is blocked
    sp["yard"]["polygon"] = [[-25, -20], [50, -20], [50, 22.0], [-25, 22.0]]
    pose, (R, L) = fit_setup_pose(sp)
    assert R is not None and R < 21.2 and pose[1] < 21.0


def test_deploy_dock_feeds_v3_layout_keys(tmp_path):
    """deploy.dock: a 32-key export turns on the layout features (LayoutObs of the spec); 25-key experts unchanged."""
    from pathlib import Path

    import yaml as _y

    from deploy.dock import DockObs, load_expert
    from rl.expert.multi_env import MultiAdapter
    from rl.expert.train_slots import export_v3
    from rl.ppo import PPO, PPOConfig
    spec = _y.safe_load(Path("scenarios/alley_dock_v1_vnl56_map_council_bluffs_whs.yaml").read_text())
    ctx = DockObs(spec, {})
    old = load_expert("data/models/deploy/expert_v2.ts", ctx)
    assert not ctx.need_layout and len(ctx.obs()) == 25
    ma = MultiAdapter(2, LayoutPool([base_spec()]), seed=0, speed="human")
    PPO(ma, PPOConfig(seed=0)).save(tmp_path / "v3.pt", role="expert")
    export_v3(tmp_path / "v3.pt", str(tmp_path / "expert_v3.ts"))
    e = load_expert(str(tmp_path / "expert_v3.ts"), ctx)
    o = ctx.obs()
    assert ctx.need_layout and set(LAYOUT_OBS) <= set(o) and -1.0 <= e(o) <= 1.0
    assert o["slot_width"] == pytest.approx(3.7 / 4, abs=1e-6) and o["front_room"] == pytest.approx(21.5 / 40, abs=0.03)
    assert -1.0 <= old(o) <= 1.0


def test_sweeps_key_includes_layout_for_v3_only(tmp_path):
    from lofisim import sweeps as W
    from rl.expert.multi_env import MultiAdapter
    from rl.expert.train_slots import export_v3
    from rl.ppo import PPO, PPOConfig
    ma = MultiAdapter(2, LayoutPool([base_spec()]), seed=0, speed="human")
    PPO(ma, PPOConfig(seed=0)).save(tmp_path / "v3.pt", role="expert")
    v3 = str(tmp_path / "expert_v3.ts")
    export_v3(tmp_path / "v3.pt", v3)
    a, b = base_spec(), base_spec()
    b["yard"]["polygon"] = [[-25, -20], [50, -20], [50, 30], [-25, 30]]
    v2 = "data/models/deploy/expert_v2.ts"
    assert W.observes_layout(v3) and not W.observes_layout(v2)
    assert W.geometry_key(a, v2) == W.geometry_key(b, v2)
    assert W.geometry_key(a, v3) != W.geometry_key(b, v3)
    poses = W.candidates(1)
    assert W.build_spec(b, poses, layout=True)["yard"]["polygon"] == canonical_spec(b)["yard"]["polygon"]


def test_circle_obstacles_kept_as_circles():
    """Circle obstacles stay circles in the pool: the env's obstacle clearance equals lofisim.scenario's."""
    sp = canonical_spec(base_spec())
    sp["obstacles"] = [{"type": "circle", "center": [6.0, 10.0], "radius": 0.5},
                       {"type": "rect", "center": [-8.0, 5.0], "yaw": 0.3, "half_length": 2.0, "half_width": 1.0}]
    pool = LayoutPool([sp])
    assert pool.circles.shape[1] == 1 and pool.rects.shape[1] == 1
    env = MultiDockEnv(16, pool, seed=0, start_noise=(8.0, 0.5, 0.2))
    env.reset()
    rects = env.sc.rects(env.state, env.params)
    ref = S.obstacle_clearance(scenario_from_spec(sp), rects)
    assert torch.allclose(env.obstacle_clearance(rects), ref, atol=1e-5)


def test_rollout_successes_keeps_only_successful_attempts():
    from rl.expert.multi_env import MultiAdapter
    from rl.expert.train_slots import rollout_successes
    from rl.ppo import PPO, PPOConfig
    ad = MultiAdapter(8, LayoutPool([base_spec()]), seed=0, speed="human")
    ppo = PPO(ad, PPOConfig(seed=0))
    O, A, succ, lay = rollout_successes(ppo.ac, ad, torch.full((8,), 0.2), steps=30)
    assert not bool(succ.any()) and O.shape == (0, 32) and A.shape == (0,)  # nothing docks in 3 s
    assert ad.env.auto_reset and lay.shape == (8,)


def test_layout_obs_uses_layout_yard():
    from lofisim.multi import LayoutObs
    sp = base_spec()
    big = copy.deepcopy(sp)
    big["yard"]["polygon"] = [[-80, -60], [120, -60], [120, 90], [-80, 90]]
    big["layout_yard"] = {"polygon": sp["yard"]["polygon"]}
    st = torch.tensor([[32.0, 21.0, sp["start"]["tractor_yaw"], 0.0, 0.0, 0.0]])
    p = K.ParamRanges.nominal(sp["rig"]).sample(1, "cpu")
    assert torch.allclose(LayoutObs(big)(st, p), LayoutObs(sp)(st, p))
    del big["layout_yard"]
    assert not torch.allclose(LayoutObs(big)(st, p), LayoutObs(sp)(st, p))


def test_precision_approach_reaches_handoff_tolerance():
    """deploy.route_drive.PrecisionApproach (finite-horizon LQR on lateral / yaw / hitch) brings the rig from a
    typical end-of-route offset 20 m out to <= 0.15 m / 1 deg / 1 deg at the handoff pose (lofisim kinematics)."""
    from deploy.route_drive import PrecisionApproach, RouteDriveConfig
    sp = base_spec()
    p = K.ParamRanges.nominal(sp["rig"]).sample(1, "cpu")
    goal = torch.tensor([32.0, 21.0, -math.pi / 2, 0.0])
    for lat, psi, h in ((0.3, 0.05, -0.08), (-0.3, -0.05, 0.08)):
        pa = PrecisionApproach(goal, p, RouteDriveConfig())
        pos = goal[:2] - 20.0 * K.fwd(goal[2]) + lat * K.left(goal[2])
        st = torch.tensor([[float(pos[0]), float(pos[1]), float(goal[2]) + psi, h, 0.0, 0.0]])
        for _ in range(3000):
            v = abs(float(st[0, K.V]))
            r = pa.update(st, coast=v * 0.6 + v * v / 1.6)
            if r["done"]:
                break
            st = K.advance(st, torch.tensor([r["speed"]]), torch.tensor([r["steer"]]), p, 0.1)
        for _ in range(60):
            st = K.advance(st, torch.tensor([0.0]), torch.tensor([r["steer"]]), p, 0.1)
        along, lat_e, psi_e, h_e = pa.frame(st)
        assert math.hypot(along, lat_e) <= 0.15 and abs(psi_e) <= math.radians(1) and abs(h_e) <= math.radians(1)
