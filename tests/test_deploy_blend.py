import itertools

import pytest

from deploy import blend

DT = 0.02


def run(state, n, human, expert, lam, direction, expert_direction):
    outs = []
    for _ in range(n):
        o, state = blend.step(state, human, expert, lam, DT, direction=direction, expert_direction=expert_direction)
        outs.append(o)
    return outs, state


def max_step(outs):
    return max(abs(b - a) for a, b in itertools.pairwise(outs))


def test_direct_flip_fades_and_never_applies_old_command():
    st = blend.BlendState()
    outs, st = run(st, 200, 0.0, 0.8, 1.0, -1, -1)
    assert outs[-1] == pytest.approx(0.8)
    # gear engages forward; the expert has a fresh forward command of -0.5
    after, st = run(st, 200, 0.0, -0.5, 1.0, 1, 1)
    seq = [outs[-1]] + after
    assert max_step(seq) <= blend.BlendConfig().handover_rate * DT + 1e-9  # no step at engagement
    assert all(b <= a + 1e-12 for a, b in itertools.pairwise(seq))  # only ever away from the old command
    assert after[-1] == pytest.approx(-0.5) and not st.handover


def test_stale_old_command_after_flip_goes_to_human():
    st = blend.BlendState()
    _, st = run(st, 200, 0.1, 0.9, 1.0, -1, -1)
    # forward engaged but the expert still sends its reverse-tagged command: it must not be applied
    after, st = run(st, 100, 0.1, 0.9, 1.0, 1, -1)
    assert after[0] < 0.9 and all(b <= a + 1e-12 for a, b in itertools.pairwise(after))
    assert after[-1] == pytest.approx(0.1) and st.lam == 0 and st.expert is None
    # handover finished: the human is exact and lag-free again
    o, st = blend.step(st, -0.7, None, None, DT, direction=1)
    assert o == -0.7


def test_neutral_then_engage_is_continuous():
    st = blend.BlendState()
    outs, st = run(st, 150, 0.0, -0.6, 1.0, -1, -1)
    mid, st = run(st, 10, 0.0, -0.6, 1.0, 0, -1)  # mid-shift: old command held while lam fades
    after, st = run(st, 150, 0.2, 0.4, 0.5, 1, 1)
    seq = outs[-1:] + mid + after
    assert max_step(seq) <= max(blend.BlendConfig().release_rate * 0.6, 2.0) * DT + 1e-9
    assert after[-1] == pytest.approx(0.5 * 0.4 + 0.5 * 0.2)


def test_human_lag_free_without_direction_change():
    st = blend.BlendState()
    for h in (0.0, 0.9, -0.9, 0.3):
        o, st = blend.step(st, h, None, None, DT, direction=-1)
        assert o == h


def test_rfrf_direction_tags_fade():
    """Replacement for test_coach.py::test_blend_rfrf_direction_tags under the fade-on-engagement rule."""
    st, dt, human = blend.BlendState(), 0.02, 0.1
    for gear in (-1, 1, -1, 1):
        cmd = 0.8 * gear
        # new gear engaged, expert still reports the old direction: never applied, output fades to the human
        prev = st.out
        for _ in range(60):
            out, st = blend.step(st, human, -cmd, 1.0, dt, direction=gear, expert_direction=-gear)
            assert st.lam == 0 and st.expert is None
            if prev is not None:
                assert abs(out - prev) <= 2.0 * dt + 1e-9 and abs(out - human) <= abs(prev - human) + 1e-12
            prev = out
        assert out == pytest.approx(human)
        for _ in range(100):
            out, st = blend.step(st, human, cmd, 1.0, dt, direction=gear, expert_direction=gear)
            assert abs(out - prev) < 0.06
            prev = out
        assert out == pytest.approx(cmd)
        lam = st.lam
        for _ in range(3):  # mid-shift: fade only, no new command accepted
            out, st = blend.step(st, human, -cmd, 1.0, dt, direction=0, expert_direction=-gear)
            assert st.lam < lam and st.expert == pytest.approx(cmd)
            lam = st.lam
