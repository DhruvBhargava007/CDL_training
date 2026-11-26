import copy
import math

import numpy as np
import pytest
import torch

from ats_bridge import scorer as A
from calibration.synthetic import integrate
from lofisim import DockEnv, ParamRanges, load_scenario
from lofisim import kinematics as K
from lofisim import planner as P
from lofisim import scenario as S
from lofisim.env import FAIL, OBS, OBS_DIM

RIG = load_scenario().spec["rig"]  # the YAML rig (calibrated VNL since v3)


def spec(**kw):
    s = copy.deepcopy(load_scenario().spec)
    for k, v in kw.items():
        s[k].update(v)
    return s


def run(scenario, **kw):
    return P.run(DockEnv(1, scenario=scenario, **kw), record=True)


# ---- kinematics
@pytest.mark.parametrize("sign", [-1, 1])
def test_matches_independent_constraint_integration(sign):
    L1, h, L2 = 5.6, .3, 12.2
    def v(t): return sign * (1 + .3 * math.sin(t))
    def d(t): return .35 * math.sin(.4 * t + .5)
    _, q = integrate([3., 4., .7, .6], v, d, 15, L1, h, L2, dt=1 / 400)
    pose, dt = torch.tensor([[3., 4., .7, -.1]], dtype=torch.float64), .05
    for i in range(300):
        a, b = i * dt, (i + 1) * dt
        t = [torch.tensor([x], dtype=torch.float64) for x in (v(a), v(b), d(a), d(b), L1, h, L2)]
        pose = K.rk4(pose, t[0], t[1], t[2], t[3], dt, t[4], t[5], t[6])
    want = np.array([*q[-1][:3], q[-1][3] - q[-1][2]])
    assert pose[0].numpy() == pytest.approx(want, abs=2e-3)


def test_signs():
    one = torch.ones(1)
    # forward + left steer: yaw grows (CCW), facing north moves -z
    x, z, w, _ = K.rates(0 * one, 0 * one, one, .2 * one, 5.6 * one, .3 * one, 12.2 * one)
    assert x == 0 and z == -1 and w > 0
    # reversing with right steer swings the trailer's nose clockwise relative to the tractor (hitch falls)
    r = K.rates(0 * one, 0 * one, -one, -.2 * one, 5.6 * one, .3 * one, 12.2 * one)
    assert r[2] > 0 and r[3] < 0
    # forward straight: hitch decays; reverse straight: grows
    assert K.rates(0 * one, .3 * one, one, 0 * one, 5.6 * one, .3 * one, 12.2 * one)[3] < 0
    assert K.rates(0 * one, .3 * one, -one, 0 * one, 5.6 * one, .3 * one, 12.2 * one)[3] > 0


def test_steer_rate_and_speed_limits():
    e = DockEnv(1)
    st = e.state
    for _ in range(10):
        st = K.advance(st, -torch.ones(1), torch.ones(1), e.params, .1)
    assert st[0, K.STEER] == pytest.approx(.53 * RIG["max_steer"], rel=1e-4)
    assert -1 < st[0, K.V] < -.6


# ---- geometry against the scorer's independent implementation
def test_collision_and_yard_match_scorer():
    sc = load_scenario(dtype=torch.float64)
    g = torch.Generator().manual_seed(0)
    n = 4000
    lo = torch.tensor([-30., -25, -math.pi, -1, 0, 0], dtype=torch.float64)
    hi = torch.tensor([55., 45, math.pi, 1, 0, 0], dtype=torch.float64)
    st = lo + (hi - lo) * torch.rand(n, 6, dtype=torch.float64, generator=g)
    p = DockEnv(n).params
    p = K.Params(**{k: v.double() for k, v in vars(p).items()})
    rects = sc.rects(st, p)
    hit, out = S.clearance(sc, rects) < 0, S.outside_yard(sc, rects)
    poly, rig = [tuple(q) for q in sc.spec["yard"]["polygon"]], A.Rig.build(sc.spec, None)
    axle, yaw2 = K.trailer_axle(st, p), K.trailer_yaw(st)
    for i in range(n):
        a = A.Body(*st[i, :3].tolist(), rig.tractor_front, rig.tractor_rear, rig.tractor_half)
        b = A.Body(*axle[i].tolist(), float(yaw2[i]), rig.trailer_front, rig.trailer_rear, rig.trailer_half)
        assert bool(out[i]) == (not all(A.contained(poly, q.corners()) for q in (a, b)))
        assert bool(hit[i]) == any(q.touches_circle(*c, .2) for q in (a, b) for c in sc.spec["cones"]["positions"])
    assert 20 < hit.sum() < n / 2 and 20 < out.sum() < n


def test_concave_yard():
    poly = torch.tensor([[0., 0], [10, 0], [10, 10], [5, 4], [0, 10]])
    sc = load_scenario()
    sc.polygon = poly
    straddle = torch.tensor([[5., 5.5, math.pi / 2, 3.5, .5]])[None]  # corners may be in, notch vertex is not
    assert bool(S.outside_yard(sc, straddle))


# ---- env
def action_env(n=1, **kw):
    return DockEnv(n, speed_mode="action", auto_reset=False, **kw)


def old_env(n=1, **kw):  # the pre-2026-11-25 rules: failures terminate
    return action_env(n, rules="terminate", **kw)


def drive(e, mode, secs, steer=0.):
    for _ in range(round(secs / e.dt)):
        out = e.step(torch.tensor([[steer, mode]]).expand(e.B, 2))
    return out


def test_obs_layout_and_direction():
    e = action_env(2)
    o = e.reset()
    assert o.shape == (2, OBS_DIM) and len(OBS) == OBS_DIM and torch.isfinite(o).all()
    o = drive(e, -1, 3)[0]
    assert (o[:, OBS.index("speed")] < -.3).all() and (o[:, OBS.index("gear")] == -1).all()
    o = drive(e, 1, .1)[0]  # asked for forward while still rolling back
    assert (o[:, OBS.index("wanted_gear")] == 1).all() and (o[:, OBS.index("gear")] == -1).all()
    o = drive(e, 1, 5)[0]
    assert (o[:, OBS.index("speed")] > .3).all() and (o[:, OBS.index("gear")] == 1).all()


def test_shift_needs_standstill_and_delay():
    e = action_env(ranges=ParamRanges.nominal(spec()["rig"], shift_delay=1.5))
    drive(e, -1, 4)
    still = 0
    for _ in range(80):
        before = int(e.gear)
        drive(e, 1, .1)
        if int(e.gear) != before:
            break
        still = still + 1 if abs(float(e.state[0, K.V])) < .05 else 0
    assert int(e.gear) == 1 and 14 <= still <= 17


def test_repeated_rfrf_matches_scorer():
    e = old_env()
    sc = A.Scorer(e.sc.spec, A.Rig.build(e.sc.spec, None), frame="scenario", rules="terminate")
    t = [0.]
    def feed():
        s, ax = e.state, K.trailer_axle(e.state, e.params)[0].tolist()
        q = {"truck": s[0, :3].tolist(), "trailer": [*ax, float(K.trailer_yaw(s))]}
        row = {f"{b}.world.placement.{k}": v for b, qq in q.items() for k, v in zip(("x", "z", "yaw"), qq)}
        sc.feed(row | {"truck.speed": float(s[0, K.V]), "paused_sim_us": int(t[0] * 1e6), "trailer.connected": True})
    feed()
    # forward positioning first, then four reverse/forward cycles, then a blip too short to count
    for mode, secs in ((1, 3), (-1, 6), (1, 5), (-1, 5), (0, 2), (-1, 3), (1, 5), (-1, 6), (1, 5), (-1, 5), (1, 5),
                       (-1, 4)):
        for _ in range(round(secs / e.dt)):
            *_, info = drive(e, mode, .1, steer=.1)
            t[0] += .1
            feed()
    assert int(info["pullups"]) == sc.pull_ups == 4
    assert int(info["failure"]) == 0 and not sc.failures
    assert sc.t == pytest.approx(float(info["time"]), abs=.02)


def test_pullup_needs_quarter_metre():
    e = action_env()
    drive(e, -1, 4)
    while int(e.gear) != 1:
        drive(e, 1, .1)
    while float(e.run) <= 0 or float(e.run) < .12:
        drive(e, 1, .1)
    drive(e, 0, 1)
    moved = float(e.run)
    assert int(e.pullups) == (moved >= .25)
    drive(e, 1, 2)
    assert int(e.pullups) == 1


def straight_in_front(e, rear_depth=-2., next_cp=2):
    """Trailer straight on the centreline."""
    L2, rear, h = RIG["trailer"]["L2"], RIG["trailer"]["rear_overhang"], RIG["tractor"]["hitch_offset"]
    z = -rear_depth + L2 + rear - h  # = kingpin ... rear axle is h behind it, towards the dock
    e.state[:] = torch.tensor([0., z, math.pi, 0., 0., 0.])
    e.next_cp[:] = next_cp


def test_leave_box_after_c2_and_reenter_still_finishes():
    e = action_env()
    straight_in_front(e)
    assert float(e.sc.trailer_errors(e.state, e.params)["depth"]) == pytest.approx(-2, abs=1e-5)
    info = drive(e, -1, 7)[4]
    assert int(info["checkpoint"]) == 2 and float(info["depth"]) > 2
    for _ in range(2):  # out and back in, twice
        info = drive(e, 1, 14)[4]
        assert float(info["depth"]) < 0 and int(info["checkpoint"]) == 2
        info = drive(e, -1, 14)[4]
    drive(e, 1, 10)
    snap = e.snap_state[0, 2].clone()
    for _ in range(600):
        _, _, term, _, info = drive(e, 0 if float(info["depth"]) > 16.6 else -1, .1)
        if bool(term):
            break
    assert bool(info["success"]) and int(info["checkpoint"]) == 3 and int(info["pullups"]) == 3
    assert torch.equal(e.snap_state[0, 2], snap)  # re-entry does not overwrite the C2 snapshot


def test_stop_must_hold():
    e = action_env()
    straight_in_front(e, 16.9, next_cp=3)
    for i in range(1, 12):
        _, _, term, _, _ = drive(e, 0, .1)
        assert bool(term) == (i >= 10)
        if term:
            break


def test_c3_order_and_tolerance():
    e = action_env(2)
    straight_in_front(e, 16.9, next_cp=1)  # C1 and C2 not crossed yet: C1, C2, then a full hold
    n = 0
    while not bool(drive(e, 0, .1)[2].any()):
        n += 1
    assert n >= 11
    m = load_scenario().spec
    touch = m["box"]["width"] / 2 - m["cones"]["radius"] - m["rig"]["trailer"]["width"] / 2
    assert m["checkpoints"]["C3"]["max_lateral"] < touch
    e = action_env(2)
    straight_in_front(e, 16.9, next_cp=3)
    e.state[:, 0] = torch.tensor([.24, .27])
    info = drive(e, 0, 1.0)[4]
    assert info["success"].tolist() == [True, False] and info["failure"].tolist() == [0, 0]


def test_failures_and_truncation_distinct():
    e = old_env(4, scenario=spec(failure={"time_limit_s": 3.0}))
    e.state[0, 0] = 49.0                                  # nose outside the yard
    e.state[1, :4] = torch.tensor([0., -.2, math.pi / 2, 0.])  # across the cones
    e.state[2, 3] = 1.06
    _, _, term, trunc, info = drive(e, 0, .1)
    assert info["failure"].tolist() == [FAIL["yard"], FAIL["cone"], FAIL["hitch"], 0]
    assert term.tolist() == [True, True, True, False] and not trunc.any()
    e = old_env(1, scenario=spec(failure={"time_limit_s": 3.0}))
    _, _, term, trunc, info = drive(e, 0, 3)
    assert bool(trunc) and not bool(term) and int(info["failure"]) == FAIL["timeout"]


def test_autoreset_info_and_reward_terms():
    e = DockEnv(3, speed_mode="action", start_noise=(.5, .03, .03), rules="terminate")
    e.state[1, 3] = 1.06
    o, r, term, _trunc, info = e.step(torch.zeros(3, 2))
    assert term.tolist() == [False, True, False]
    assert torch.allclose(r, sum(info["reward_terms"].values())) and info["reward_terms"]["failure"][1] == -20
    assert not torch.allclose(o[1], info["final_obs"][1]) and torch.equal(o[0], info["final_obs"][0])
    assert float(e.time[1]) == 0 and float(e.time[0]) > 0 and int(e.next_cp[1]) == 1


def test_masked_reset_leaves_others():
    e = action_env(3)
    drive(e, -1, 2)
    before = e.state.clone()
    e.reset(torch.tensor([False, True, False]))
    assert torch.equal(e.state[[0, 2]], before[[0, 2]]) and float(e.state[1, 4]) == 0
    with pytest.raises(ValueError, match="not been crossed"):
        e.reset(None, checkpoint=1)
    with pytest.raises(ValueError, match="expected action"):
        e.step(torch.zeros(3, 1))


def test_failure_after_pullups_returns_to_checkpoint():
    e = DockEnv(1, speed_mode="action", reset_to="checkpoint", rules="terminate")
    straight_in_front(e)
    drive(e, -1, 5)
    drive(e, 1, 10)
    drive(e, -1, 4)
    assert int(e.next_cp) == 3 and int(e.pullups) == 1
    t, snap = float(e.time), e.snap_state[0, 2].clone()
    e.state[0, 3] = 1.06
    _, _, term, _, info = drive(e, -1, .1)
    assert bool(term) and int(info["failure"]) == FAIL["hitch"]
    assert torch.equal(e.state[0, :4], snap[:4]) and float(e.state[0, 4]) == 0
    assert int(e.next_cp) == 3 and int(e.pullups) == 1 and float(e.time) > t
    drive(e, 1, 5)  # forward directly after a reload is positioning, as in the scorer
    assert int(e.pullups) == 1
    drive(e, -1, 5)
    drive(e, 1, 5)
    assert int(e.pullups) == 2


def test_randomized_params_stay_in_range_and_differ():
    r = ParamRanges.randomized(spec()["rig"])
    e = DockEnv(512, ranges=r, seed=3)
    for k, v in vars(e.params).items():
        lo, hi = getattr(r, k)
        assert lo <= float(v.min()) < float(v.max()) <= hi


# ---- feasibility
def check(o, spec_):
    c = spec_["checkpoints"]["C3"]
    assert bool(o["success"]) and float(o["clearance"]) > 0.02
    assert abs(float(o["final_lateral"])) <= c["max_lateral"] and abs(float(o["final_heading"])) <= c["max_heading"]
    assert c["min_depth"] <= float(o["depth"]) <= spec_["box"]["depth"]


def test_feasible_from_nominal_start():
    s = spec()
    o = run(s)
    check(o, s)
    assert int(o["pullups"]) == 0
    st = o["states"][:, 0]
    # limits respected throughout, from the states themselves
    dt = .1
    ms = s["rig"]["max_steer"]
    assert (st[1:, K.STEER] - st[:-1, K.STEER]).abs().max() <= .53 * ms * dt + 1e-5
    assert st[:, K.STEER].abs().max() <= ms + 1e-5 and st[:, K.HITCH].abs().max() < math.pi / 3
    # independent re-check of every state for contact
    rig = A.Rig.build(s, None)
    p = DockEnv(1).params
    for q in st[::5]:
        ax = K.trailer_axle(q[None], p)[0].tolist()
        for b in (A.Body(*q[:3].tolist(), rig.tractor_front, rig.tractor_rear, rig.tractor_half),
                  A.Body(*ax, float(q[2] + q[3]), rig.trailer_front, rig.trailer_rear, rig.trailer_half)):
            assert not any(b.touches_circle(*c, .2) for c in s["cones"]["positions"])


def test_feasible_needing_two_pullups():
    s = spec(start={"tractor_rear_axle": MISALIGNED[:2]})
    o = run(s)
    check(o, s)
    assert int(o["pullups"]) >= 2
    v = o["states"][:, 0, K.V]
    assert (v > .5).any() and (v < -.5).any()


def test_feasible_with_initial_forward_positioning():
    s = spec(start={"tractor_rear_axle": [14., 21.]})
    o = run(s, human={"position": (18., 18.)})
    check(o, s)
    v = o["states"][:, 0, K.V]
    first = v[v.abs() > .3][0]
    assert first > 0 and int(o["pullups"]) == 0  # forward positioning is not a pull-up


def test_render(tmp_path):
    from lofisim.render import render
    e = DockEnv(2)
    render(e.sc, e.params, torch.stack([e.state[0]] * 3), tmp_path / "a.png")
    assert (tmp_path / "a.png").stat().st_size > 5000


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS")
def test_mps_matches_cpu():
    out = []
    for d in ("cpu", "mps"):
        e = DockEnv(4, device=d, auto_reset=False)
        for i in range(60):
            o, *_ = e.step(torch.full((4, 1), .4 * math.sin(i / 10), device=d))
        out.append(o.cpu())
    assert torch.allclose(*out, atol=2e-3)


MISALIGNED = [22., 12.]  # needs 2 pull-ups with the calibrated VNL rig (was [26, 16] for the v1/v2 rig)
