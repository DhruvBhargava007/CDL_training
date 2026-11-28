import torch

from lofisim import kinematics as K
from rl.adapter import DockAdapter
from rl.expert.gear import StopAwareGear, use_stop_aware


def straight_at(ad, depth, v=0.0):
    """Every env: rig straight, facing out of the box, trailer rear at `depth`, speed v (reverse < 0)."""
    e = ad.env
    s = torch.zeros(ad.num_envs, 6)
    s[:, K.YAW] = e.sc.into_yaw + torch.pi
    d0 = e.sc.trailer_errors(s, e.params)["depth"]
    s[:, :2] = s[:, :2] + (depth - d0)[:, None] * e.sc.into
    s[:, K.V] = v
    e.state = s
    e.gear = torch.full_like(e.gear, -1)
    e.time = torch.full_like(e.time, 10.0)  # not fresh: no positioning move


def gear_mode(ad):
    return ad.gear(torch.full((ad.num_envs,), 0.5), ad._signals())


def test_skillgear_stands_still_past_the_box_and_stopaware_eases_forward():
    ad = DockAdapter(4, speed="skill", rigs=True)
    straight_at(ad, ad.env.sc.box_depth + 0.5)
    assert (gear_mode(ad) == 0).all()  # the SkillGear deadlock this module works around
    use_stop_aware(ad)
    assert isinstance(ad.gear, StopAwareGear)
    straight_at(ad, ad.env.sc.box_depth + 0.5)
    assert (gear_mode(ad) == 1).all()
    straight_at(ad, 17.0)  # inside C3's depth window, standing: stay parked
    assert (gear_mode(ad) == 0).all()


def test_stopaware_stops_early_enough_to_coast():
    ad = use_stop_aware(DockAdapter(4, speed="skill", rigs=True))
    c3 = ad.env.sc.spec["checkpoints"]["C3"]["min_depth"]
    straight_at(ad, c3 - 1.0, v=-1.5)  # coast at 1.5 m/s is > 1.6 m for every sampled rig
    assert (gear_mode(ad) == 0).all()
    straight_at(ad, c3 - 1.0, v=0.0)  # standing short of the box depth: keep reversing
    assert (gear_mode(ad) == -1).all()


def test_use_stop_aware_is_a_noop_for_scripted_human_speed():
    ad = DockAdapter(2, speed="human", rigs=True)
    assert use_stop_aware(ad).gear is None
