"""Recover-first rules (2026-11-25): lofisim DockEnv and ats_bridge.scorer, separately and cross-checked."""
import copy
import math
import sys
from pathlib import Path

import pytest
import torch

from ats_bridge import scorer as A
from lofisim import DockEnv, load_scenario
from lofisim import kinematics as K
from lofisim import scenario as S
from lofisim.env import FAIL, OBS_DIM, RESCUE

sys.path.insert(0, str(Path(__file__).parent))
from crosscheck_util import compare, episodes

BASE = load_scenario().spec


def spec(**kw):
    s = copy.deepcopy(BASE)
    for k, v in kw.items():
        s[k] = {**s.get(k, {}), **v}
    return s


def env(n=1, **kw):
    return DockEnv(n, speed_mode="action", auto_reset=False, **kw)


def drive(e, mode, secs, steer=0.):
    for _ in range(round(secs / e.dt)):
        out = e.step(torch.tensor([[steer, mode]]).expand(e.B, 2))
    return out


def straight_in_front(e, depth=-3.0):
    """Trailer straight on the box centreline, rear `depth` m from the opening (negative = outside), past C1."""
    p, sc = e.params, e.sc
    tail = float(p.L2[0]) + sc.spec["rig"]["trailer"]["rear_overhang"]
    # facing out of the box (yaw = into_yaw + pi); rear axle ahead of the trailer rear by tail + hitch offset
    yaw = sc.into_yaw + math.pi
    x0, z0 = sc.box_center.tolist()
    ix, iz = sc.into.tolist()
    d = tail - float(p.hitch_offset[0]) - depth
    e.state[:, :4] = torch.tensor([x0 - ix * d, z0 - iz * d, K.wrap(torch.tensor(yaw)).item(), 0.])
    e.next_cp[:] = 2
    e._snapshot(torch.ones(e.B, dtype=torch.bool), torch.ones(e.B, dtype=torch.long))


# ---- lofisim
def test_default_rules_and_obs_unchanged():
    e = DockEnv(2)
    assert e.rules == "recover" and e.reset().shape == (2, OBS_DIM) and OBS_DIM == 21
    with pytest.raises(ValueError):
        DockEnv(1, rules="bogus")


def test_cone_contact_is_one_penalty_per_episode_and_not_terminal():
    e = env()
    e.state[0, :4] = torch.tensor([0., -.2, math.pi / 2, 0.])  # across the cones at the opening
    _, _r, term, trunc, info = drive(e, 0, .5)
    assert not bool(term | trunc) and int(info["encroachments"]) == 1 and bool(info["encroaching"])
    assert float(info["penalty_points"]) == BASE["penalties"]["encroachment"]
    e.state[0, :2] = torch.tensor([20., 20.])  # clear of everything
    drive(e, 0, .2)
    e.state[0, :2] = torch.tensor([0., -.2])  # a second contact episode
    *_, info = drive(e, 0, .3)
    assert int(info["encroachments"]) == 2 and int(info["failure"]) == 0


def test_box_line_and_yard_line_are_encroachments():
    e = env(2)
    sc = e.sc
    e.state[0, :4] = torch.tensor([4., -15., math.pi / 2, 0.])  # tractor across both box lines, between cones
    e.state[1, :4] = torch.tensor([48.5, 10., -math.pi / 2, 0.])  # nose over the yard line
    rects = sc.rects(e.state, e.params)
    assert S.encroachment(sc, rects).tolist() == [True, True]
    assert (S.clearance(sc, rects)[0] > 0) and not bool(S.outside_yard(sc, rects)[0])
    *_, info = drive(e, 0, .1)
    assert info["encroachments"].tolist() == [1, 1] and not info["rescued"].any()


def test_encroachment_and_hard_stop_geometry_match_scorer():
    sc = load_scenario(dtype=torch.float64)
    g = torch.Generator().manual_seed(1)
    n = 3000
    lo = torch.tensor([-35., -30, -math.pi, -1, 0, 0], dtype=torch.float64)
    hi = torch.tensor([60., 50, math.pi, 1, 0, 0], dtype=torch.float64)
    st = lo + (hi - lo) * torch.rand(n, 6, dtype=torch.float64, generator=g)
    st[: n // 2, :2] = torch.tensor([0., -9.]) + 4 * torch.randn(n // 2, 2, dtype=torch.float64, generator=g)
    p = DockEnv(n).params
    p = K.Params(**{k: v.double() for k, v in vars(p).items()})
    rects = sc.rects(st, p)
    enc, hard = S.encroachment(sc, rects), S.hard_stop(sc, rects, 5.0)
    s = A.Scorer(sc.spec, A.Rig.build(sc.spec, None), "scenario")
    rig, poly = s.rig, s.poly
    axle, yaw2 = K.trailer_axle(st, p), K.trailer_yaw(st)
    lines = 0
    for i in range(n):
        a = A.Body(*st[i, :3].tolist(), rig.tractor_front, rig.tractor_rear, rig.tractor_half)
        b = A.Body(*axle[i].tolist(), float(yaw2[i]), rig.trailer_front, rig.trailer_rear, rig.trailer_half)
        hit = s._encroaching(a, b)
        assert bool(enc[i]) == (hit is not None), i
        lines += bool(hit and "box_" in hit)
        far = any(A.outside_distance(poly, q) > 5.0 for body in (a, b) for q in body.corners())
        assert bool(hard[i]) == far, i
    assert lines > 20 and 50 < int(enc.sum()) < n and 20 < int(hard.sum()) < n / 2


def test_jackknife_warning_then_hard_hitch_rescue_keeps_time_and_counts():
    e = env()
    straight_in_front(e)
    drive(e, -1, 3)
    t, snap = float(e.time), e.snap_state[0, 1].clone()
    e.state[0, 3] = 1.2  # over the jackknife warning, under the hard limit
    *_, info = drive(e, -1, .1)
    assert int(info["jackknifes"]) == 1 and not bool(info["rescued"])
    drive(e, -1, .3)
    assert int(e.jackknifes) == 1  # one episode
    e.state[0, 3] = 1.7
    _, _, term, trunc, info = drive(e, -1, .1)
    assert bool(info["rescued"]) and int(info["rescue_reason"]) == RESCUE["hard_hitch"] and not bool(term | trunc)
    assert int(info["rescues"]) == 1 and int(info["jackknifes"]) == 1
    assert torch.allclose(e.state[0, :4], snap[:4]) and float(e.state[0, K.V]) == 0
    assert int(e.next_cp) == 2 and float(e.time) > t and int(e.seg_pullups) == 0
    assert info["reward_terms"]["rescue"].item() == e.w["rescue"] < 0
    assert info["reward_terms"]["jackknife"].item() == 0


def test_rfrf_recovery_episode_pullups_rescue_then_success():
    """Back, pull up, back, pull up ... in one segment: penalties each time, a rescue at the limit, and the
    attempt still finishes. Pull-up counts survive the rescue; the segment count restarts."""
    e = env(scenario=spec(rescue={"max_pullups_per_segment": 3}))
    straight_in_front(e, depth=-4.0)
    for k in range(2):
        drive(e, -1, 4)
        drive(e, 1, 4)
    assert int(e.pullups) == 2 and int(e.seg_pullups) == 2 and int(e.rescues) == 0
    drive(e, -1, 4)
    *_, info = drive(e, 1, 4)
    assert int(e.rescues) == 1 and int(e.pullups) == 3 and int(e.seg_pullups) == 0
    assert int(e.next_cp) == 2
    t = float(e.time)
    # now finish: reverse straight into the box, stop and hold
    while int(e.next_cp) < 3:
        drive(e, -1, .1)
    for _ in range(400):
        err = e.sc.trailer_errors(e.state, e.params)
        mode = -1 if float(err["depth"]) < BASE["checkpoints"]["C3"]["min_depth"] + 0.4 else 0
        _, _, term, trunc, info = drive(e, mode, .1)
        if bool(term | trunc):
            break
    assert bool(info["success"]) and float(info["time"]) > t
    assert int(info["pullups"]) == 3 and int(info["rescues"]) == 1 and int(info["encroachments"]) == 0
    pen = BASE["penalties"]
    final = pen["final_lateral_per_m"] * abs(float(info["final_lateral"])) + \
        pen["final_heading_per_rad"] * abs(float(info["final_heading"]))
    assert float(info["score"]) == pytest.approx(3 * pen["pullup"] + final, abs=1e-4)


def test_segment_time_rescue_and_checkpoint_resets_segment():
    e = env(scenario=spec(rescue={"max_segment_s": 5.0}))
    *_, info = drive(e, 0, 4.9)
    assert not bool(info["rescued"])
    *_, info = drive(e, 0, .1)
    assert bool(info["rescued"]) and int(info["rescue_reason"]) == RESCUE["segment_time"]
    assert int(e.next_cp) == 1 and int(e.seg_steps) == 0


def test_hard_stop_terminates_and_timeout_truncates():
    e = env(2, scenario=spec(failure={"time_limit_s": 2.0}))
    e.state[0, :2] = torch.tensor([60., 10.])  # well beyond yard + margin
    e.state[1, :2] = torch.tensor([45.5, 10.])  # only a little over the line: penalty only
    _, _r, term, trunc, info = drive(e, 0, .1)
    assert term.tolist() == [True, False] and int(info["failure"][0]) == FAIL["hard_stop"]
    assert info["reward_terms"]["failure"][0] == e.w["failure"] and int(info["encroachments"][1]) == 1
    e = env(1, scenario=spec(failure={"time_limit_s": 2.0}))
    _, _, term, trunc, info = drive(e, 0, 2)
    assert bool(trunc) and not bool(term) and int(info["failure"]) == FAIL["timeout"]


def test_weights_configurable_and_autoreset_after_hard_stop():
    e = DockEnv(2, speed_mode="action", weights={"encroach": -7.0, "contact": 0.0})
    e.state[0, :4] = torch.tensor([0., -.2, math.pi / 2, 0.])
    e.state[1, :2] = torch.tensor([70., 10.])
    _o, _r, term, _trunc, info = e.step(torch.zeros(2, 2))
    assert info["reward_terms"]["encroach"][0] == -7.0 and info["reward_terms"]["contact"][0] == 0
    assert term.tolist() == [False, True] and float(e.time[1]) == 0 and int(e.encroachments[1]) == 0


def test_terminate_rules_unchanged():
    e = env(rules="terminate")
    e.state[0, :4] = torch.tensor([0., -.2, math.pi / 2, 0.])
    _, _, term, _, info = drive(e, 0, .1)
    assert bool(term) and int(info["failure"]) == FAIL["cone"] and "rescues" not in info
    assert set(info["reward_terms"]) == {"progress", "checkpoint", "success", "failure", "time", "pullup", "smooth"}


# ---- scorer
P = "world.placement"


def rows_for(e):
    def row(t, state=None):  # state: info["final_state"], the pre-rescue state of the step
        s = e.state if state is None else state
        ax = K.trailer_axle(s, e.params)[0].tolist()
        q = {"truck": s[0, :3].tolist(), "trailer": [*ax, float(K.trailer_yaw(s))]}
        r = {f"{b}.{P}.{k}": v for b, qq in q.items() for k, v in zip(("x", "z", "yaw"), qq)}
        return r | {"truck.speed": float(s[0, K.V]), "paused_sim_us": round(t * 1e6), "trailer.connected": True}
    return row


def test_scorer_penalties_rescue_resume_and_score():
    sp = spec(rescue={"max_pullups_per_segment": 2})
    e = env(scenario=sp)
    row, t = rows_for(e), [0.0]
    s = A.Scorer(sp, A.Rig.build(sp, None), "scenario")
    evs = []
    def step(mode, secs, steer=0.):
        for _ in range(round(secs / e.dt)):
            *_, info = drive(e, mode, .1, steer)
            t[0] += .1
            if s.status == "running":
                evs.extend(s.feed(row(t[0], info["final_state"])))
            if bool(info["rescued"]):
                assert s.status == "failed" and s.reset_checkpoint == "C0"
                s.resume()
                evs.extend(s.feed(row(t[0])))
        return info
    evs.extend(s.feed(row(0.)))
    for mode in (-1, 1, -1, 1):
        info = step(mode, 4)
    kinds = [(x["kind"], x.get("reason")) for x in evs]
    assert kinds.count(("penalty", "pull_up")) == 2 and ("rescue", "pullups") in kinds
    assert s.rescues == int(info["rescues"]) == 1 and s.pull_ups == int(info["pullups"]) == 2
    r = s.result()
    assert r["rules"] == "recover" and r["score"]["penalties"] == 2 * sp["penalties"]["pullup"]
    assert r["score"]["total"] == pytest.approx(r["score"]["penalties"] + sp["penalties"]["final_lateral_per_m"] *
                                                abs(r["final"]["lateral_m"]) + sp["penalties"]["final_heading_per_rad"] *
                                                abs(r["final"]["heading_rad"]))


def test_scorer_hard_stop_and_terminate_option():
    e = env()
    row = rows_for(e)
    s = A.Scorer(BASE, A.Rig.build(BASE, None), "scenario")
    s.feed(row(0.))
    e.state[0, :2] = torch.tensor([46., 10.])
    assert [x["reason"] for x in s.feed(row(.1))] == ["encroachment"] and s.status == "running"
    e.state[0, :2] = torch.tensor([60., 10.])
    assert [x["kind"] for x in s.feed(row(.2))] == ["hard_stop"] and s.result()["outcome"] == "hard_stop"
    s = A.Scorer(BASE, A.Rig.build(BASE, None), "scenario", rules="terminate")
    e.state[0, :2] = torch.tensor([46., 10.])
    assert s.feed(row(0.))[-1]["reason"] == "boundary" and s.status == "failed" and "score" not in s.result()
    with pytest.raises(A.ScoringError):
        A.Scorer(BASE, None, "scenario", rules="x")


# ---- cross-check: planner episodes through lofisim and the scorer must agree
def check_all(e, **kw):
    lo, sr = episodes(e, **kw)
    bad = {i: m for i, (a, b) in enumerate(zip(lo, sr)) if (m := compare(a, b))}
    assert not bad, bad
    return lo, sr


def test_crosscheck_noisy_sloppy_starts_touch_cones():
    e = DockEnv(48, start_noise=(1.0, .05, .05), seed=4, human={"min_clearance": -0.3})
    # +-0.5 steering bias (was +-0.2 for the v1/v2 rig): the calibrated VNL rig is more forgiving
    lo, sr = check_all(e, bias=torch.linspace(-.5, .5, 48))
    assert sum(a["encroachments"] for a in lo) >= 5 and sum(a["rescues"] > 0 for a in lo) >= 2
    assert sum(a["success"] for a in lo) >= 35
    for a, b in zip(lo, sr):
        assert b["score"]["penalties"] == pytest.approx(a["penalty_points"])
        if a["success"]:
            assert b["score"]["total"] == pytest.approx(a["score"], abs=0.02)


def test_crosscheck_pullup_rescues_and_jackknife_warnings():
    sp = spec(failure={"max_hitch": 0.5}, rescue={"max_pullups_per_segment": 2, "hard_hitch": 0.8})
    e = DockEnv(32, scenario=sp, start_noise=(1.2, .08, .08), seed=3, human={"min_clearance": -0.3})
    lo, sr = check_all(e)
    reasons = {x["reason"] for r in sr for x in r["rescue_events"]}
    assert "pullups" in reasons and sum(a["jackknifes"] for a in lo) >= 10


def test_crosscheck_segment_time_rescues_from_a_hard_start():
    sp = spec(start={"tractor_rear_axle": [14.0, 10.0]})  # (18, 10) for the v1/v2 rig; the VNL rig docks from there
    lo, _sr = check_all(DockEnv(8, scenario=sp), R=torch.linspace(5, 20, 8), max_hitch=.85)
    assert all(a["rescues"] >= 1 for a in lo)
