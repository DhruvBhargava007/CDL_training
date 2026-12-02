"""rl.expert.teacher_search.TriggerOverride: a direction head may only START a pull-up; the scripted HumanSpeed rule
keeps it going (its 14 m hysteresis) even when the head later says reverse."""
import torch

from lofisim.env import DockEnv
from rl.expert.teacher_search import DirOverride, TriggerOverride


def _env():
    env = DockEnv(num_envs=4, device="cpu", seed=0)
    env.reset()
    return env


def test_trigger_starts_and_rule_keeps_pulling():
    env = _env()
    over = TriggerOverride(env.human, env.B, "cpu")
    assert (over() == -1).all()  # at C0 the rule reverses
    over.use[:] = True
    over.dir = torch.tensor([1, 0, -1, 1])
    out = over()
    assert out.tolist() == [1, -1, -1, 1]
    assert env.human.pulling.tolist() == [True, False, False, True]
    over.dir = torch.full((4,), -1)  # the head changes its mind: the pull-up continues anyway
    assert over().tolist() == [1, -1, -1, 1]


def test_full_override_follows_head_every_step():
    env = _env()
    over = DirOverride(env.human, env.B, "cpu")
    over.use[:] = True
    over.dir = torch.tensor([1, 1, 1, 1])
    assert (over() == 1).all()
    over.dir = torch.full((4,), -1)
    assert (over() == -1).all()
