"""Batched kinematic tractor-semitrailer. SI units; conventions in INTERFACES.md.

Derivation. f(y) = (-sin y, -cos y), left l(y) = df/dy = (-cos y, sin y). Rear axle R, hitch H = R + h f1 (h > 0
ahead of the axle), trailer axle T = H - L2 f2.
    R' = v f1,  yaw1' = v tan(steer)/L1           (no slip at rear axle and steered axle)
    T' = v f1 + h yaw1' l1 - L2 yaw2' l2,  T'.l2 = 0   (no slip at trailer axle)
    f1.l2 = sin(yaw1 - yaw2), l1.l2 = cos(yaw1 - yaw2)
 => yaw2' = [v sin(yaw1 - yaw2) + h cos(yaw1 - yaw2) yaw1'] / L2
With hitch = yaw2 - yaw1:  hitch' = [-v sin(hitch) + h cos(hitch) yaw1'] / L2 - yaw1'.
"""
from dataclasses import dataclass, fields

import torch

X, Z, YAW, HITCH, V, STEER = range(6)  # state columns


def wrap(a):
    return torch.remainder(a + torch.pi, 2 * torch.pi) - torch.pi


def fwd(yaw):
    return torch.stack((-torch.sin(yaw), -torch.cos(yaw)), -1)


def left(yaw):
    return torch.stack((-torch.cos(yaw), torch.sin(yaw)), -1)


@dataclass
class Params:
    """Per-env tensors (B,)."""
    L1: torch.Tensor
    hitch_offset: torch.Tensor
    L2: torch.Tensor
    max_steer: torch.Tensor     # rad, bicycle angle
    steer_rate: torch.Tensor    # rad/s at the road wheels
    creep_rev: torch.Tensor     # m/s, magnitude
    creep_fwd: torch.Tensor
    speed_tau: torch.Tensor     # s, first-order speed response
    accel_max: torch.Tensor     # m/s^2
    shift_delay: torch.Tensor   # s stationary before a gear change takes effect

    def tensor(self):
        return torch.stack([getattr(self, f.name) for f in fields(self)], -1)

    def set_where(self, mask, other):
        for f in fields(self):
            setattr(self, f.name, torch.where(mask, getattr(other, f.name), getattr(self, f.name)))


@dataclass
class ParamRanges:
    """Uniform ranges (lo, hi). `nominal()` gives degenerate ranges. PROVISIONAL: no calibration data yet."""
    L1: tuple
    hitch_offset: tuple
    L2: tuple
    max_steer: tuple
    steer_rate: tuple
    creep_rev: tuple
    creep_fwd: tuple
    speed_tau: tuple
    accel_max: tuple
    shift_delay: tuple

    @classmethod
    def nominal(cls, rig, **over):
        """Nominal = YAML rig, the observed 0.53 normalized/s steering ramp, assumed ~1 m/s idle creep."""
        ms = rig["max_steer"]
        d = {"L1": rig["tractor"]["L1"], "hitch_offset": rig["tractor"]["hitch_offset"], "L2": rig["trailer"]["L2"],
                 "max_steer": ms, "steer_rate": 0.53 * ms, "creep_rev": 1.0, "creep_fwd": 1.2, "speed_tau": 0.6,
                 "accel_max": 0.8, "shift_delay": 1.0}
        d.update(over)
        return cls(**{k: tuple(v) if isinstance(v, (tuple, list)) else (v, v) for k, v in d.items()})

    @classmethod
    def randomized(cls, rig):
        n = cls.nominal(rig)
        def r(v, lo, hi): return (v[0] * lo, v[0] * hi)
        return cls(L1=r(n.L1, .95, 1.05), hitch_offset=(n.hitch_offset[0] - .2, n.hitch_offset[0] + .2),
                   L2=r(n.L2, .97, 1.03), max_steer=r(n.max_steer, .93, 1.07), steer_rate=r(n.steer_rate, .8, 1.8),
                   creep_rev=(.7, 1.6), creep_fwd=(.8, 1.8), speed_tau=(.4, 1.), accel_max=(.6, 1.2),
                   shift_delay=(.5, 2.))

    def sample(self, n, device, gen=None):
        out = {}
        for f in fields(self):
            lo, hi = getattr(self, f.name)
            out[f.name] = lo + (hi - lo) * torch.rand(n, device=device, generator=gen)
        return Params(**out)


def rates(yaw, hitch, v, steer, L1, h, L2):
    """(x', z', yaw', hitch'), each (...)."""
    w1 = v * torch.tan(steer) / L1
    w2 = (-v * torch.sin(hitch) + h * torch.cos(hitch) * w1) / L2
    return -v * torch.sin(yaw), -v * torch.cos(yaw), w1, w2 - w1


def rk4(pose, v0, v1, s0, s1, dt, L1, h, L2):
    """pose (..., 4) = x, z, yaw, hitch; v and steer vary linearly over dt."""
    def f(p, a):
        return torch.stack(rates(p[..., 2], p[..., 3], v0 + a * (v1 - v0), s0 + a * (s1 - s0), L1, h, L2), -1)
    dt_ = dt[..., None] if torch.is_tensor(dt) and dt.dim() else dt
    k1 = f(pose, 0.)
    k2 = f(pose + dt_ / 2 * k1, .5)
    k3 = f(pose + dt_ / 2 * k2, .5)
    k4 = f(pose + dt_ * k3, 1.)
    return pose + dt_ / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def advance(state, v_target, steer_cmd, p: Params, dt):
    """One physics substep. state (B, 6); v_target signed m/s; steer_cmd normalized [-1, 1]."""
    v0, s0 = state[:, V], state[:, STEER]
    a = torch.minimum(torch.maximum((v_target - v0) / p.speed_tau, -p.accel_max), p.accel_max)
    v1 = v0 + a * dt
    # come to a genuine standstill instead of an exponential tail
    v1 = torch.where((v_target == 0) & (v1.abs() < 0.02), torch.zeros_like(v1), v1)
    target = steer_cmd.clamp(-1, 1) * p.max_steer
    step = p.steer_rate * dt
    s1 = s0 + torch.minimum(torch.maximum(target - s0, -step), step)
    pose = rk4(state[:, :4], v0, v1, s0, s1, dt, p.L1, p.hitch_offset, p.L2)
    return torch.cat((pose[:, :2], wrap(pose[:, 2:4]), v1[:, None], s1[:, None]), 1)


def hitch_point(state, p):
    return state[:, :2] + p.hitch_offset[:, None] * fwd(state[:, YAW])


def trailer_yaw(state):
    return wrap(state[:, YAW] + state[:, HITCH])


def trailer_point(state, p, behind_kingpin):
    """World point on the trailer centreline, `behind_kingpin` metres (float or (B,)) behind the kingpin."""
    b = behind_kingpin[:, None] if torch.is_tensor(behind_kingpin) else behind_kingpin
    return hitch_point(state, p) - b * fwd(trailer_yaw(state))


def trailer_axle(state, p):
    return trailer_point(state, p, p.L2)
