"""Pure steering blend with rate limiting. No I/O.

The human command is never rate-limited, so at lam = 0 the human has exact, lag-free control. Only lam and the
expert command are limited. A bad or stale expert makes lam fade to 0 with the last expert command held.

Direction: backing and pulling forward need opposite steering, so expert commands carry the direction they were
computed for. Pass direction (engaged gear: -1 reverse, 0 neutral or mid-shift, +1 forward) and
expert_direction. A missing or different tag counts as stale. While neutral, lam fades and the old command is
held (the truck is standing still). As soon as the new direction engages, the old command is dropped at once and
never applied again; assistance ramps up from zero again. The executed output does not step: it fades from the
last executed value to the new target (human, or human blended with a fresh new-direction expert) at
handover_rate. During that handover only, the human command is rate-limited too; afterwards it is exact again.
direction=None disables the check. Limits are ASSUMPTIONS to tune on the rig.
"""
import math
from dataclasses import dataclass


@dataclass(frozen=True)
class BlendConfig:
    lam_rate: float = 1.0  # 1/s
    release_rate: float = 4.0  # 1/s, used when fading out a stale expert
    expert_rate: float = 2.0  # normalized steering per s
    max_age: float = 0.25  # s
    max_dt: float = 0.1  # s, caps the step after a stall
    handover_rate: float = 2.0  # normalized steering per s, output fade after a direction change


@dataclass(frozen=True)
class BlendState:
    lam: float = 0.0
    expert: float | None = None
    expert_dir: int | None = None  # direction the held command was computed for
    out: float | None = None  # last executed output
    handover: bool = False  # fading from `out` after a direction change


def clamp(x, lo, hi):
    return min(hi, max(lo, x))


def limit(prev, target, rate, dt):
    return prev + clamp(target - prev, -rate * dt, rate * dt)


def blend(human, expert, lam):
    return lam * expert + (1 - lam) * human


def step(state, human, expert, lam, dt, cfg=BlendConfig(), expert_age=0.0, direction=None,
         expert_direction=None):
    """One frame. expert and lam may be None or non-finite. Returns (executed in [-1, 1], new state)."""
    if not math.isfinite(human):
        raise ValueError("human steering is not finite")
    dt = clamp(dt, 0.0, cfg.max_dt) if math.isfinite(dt) else 0.0
    human = clamp(human, -1.0, 1.0)
    handover = state.handover
    if direction not in (None, 0) and state.expert is not None and state.expert_dir != direction:
        handover = state.out is not None  # drop the old command, but do not step the output
        state = BlendState(out=state.out)
    ok = (expert is not None and lam is not None and math.isfinite(expert) and math.isfinite(lam)
          and 0 <= expert_age <= cfg.max_age
          and (direction is None or (direction != 0 and expert_direction == direction)))
    if ok:
        target = clamp(expert, -1.0, 1.0)
        # start from the human command when engaging from zero, so engagement cannot jump
        prev = human if state.expert is None or state.lam == 0 else state.expert
        e = limit(prev, target, cfg.expert_rate, dt)
        tag = expert_direction
        la = limit(state.lam, clamp(lam, 0.0, 1.0), cfg.lam_rate, dt)
    else:
        e, tag = state.expert, state.expert_dir
        la = 0.0 if e is None else limit(state.lam, 0.0, cfg.release_rate, dt)
    out = human if e is None or la == 0 else clamp(blend(human, e, la), -1.0, 1.0)
    if handover:
        target = out
        out = limit(state.out, target, cfg.handover_rate, dt)
        handover = abs(out - target) > 1e-9
    return out, BlendState(la, e, tag, out, handover)
