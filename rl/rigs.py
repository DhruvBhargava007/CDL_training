"""Rig domain randomization centred on the calibrated Volvo VNL + 53 ft tri-axle dry van (the YAML rig since v3:
L1 4.997, hitch 0.384, L2 11.814, max steer 0.698), keeping the provisional pre-calibration 53 ft rig, the measured
28 ft ATS rig and the hull of all for robustness.

ASSUMPTIONS: "53" is the provisional YAML v1/v2 rig (never measured); the 28 ft values were measured in
ATS (L1 6.33-6.51, hitch 0.12, L2 6.67, max steer 0.698). Steering rate is the measured keyboard ramp,
0.5-0.6 normalized/s, so steer_rate (rad/s) = rate * max_steer. Creep 0.8-1.5 m/s both ways.
Only L1, hitch offset, L2 and max steer vary the rig; overhangs and widths still come from the YAML for every rig
(lofisim reads them from the spec), so a short rig is simulated with the 53 ft trailer's rear overhang.
"""
from dataclasses import dataclass

import torch

from lofisim.kinematics import Params

# name: (lo, hi) per rig parameter
RIG_53 = {"L1": (5.35, 5.85), "hitch_offset": (0.15, 0.45), "L2": (11.8, 12.6), "max_steer": (0.58, 0.66)}
RIG_28 = {"L1": (6.25, 6.6), "hitch_offset": (0.05, 0.2), "L2": (6.45, 6.9), "max_steer": (0.66, 0.73)}
# measured live in ATS: Volvo VNL + scs_box.dry_53_3ax, L1 4.964, hitch 0.383, L2 11.762 (mean of the 3 trailer
# axles; spread 2.87 m, so the effective L2 is uncertain until calibrated); max steer not measured yet
# calibrated (calibration/RESULTS.md, now the YAML rig): L1 4.997 +- 0.012, hitch 0.384, L2 11.814 +- 0.034,
# max steer 0.698. Ranges are several sigma wide: one rig, one session.
RIG_VNL = {"L1": (4.93, 5.07), "hitch_offset": (0.36, 0.41), "L2": (11.6, 12.05), "max_steer": (0.67, 0.72)}
HULL = {"L1": (4.8, 6.6), "hitch_offset": (0.1, 0.45), "L2": (6.5, 12.5), "max_steer": (0.58, 0.73)}
RIGS = {"53": RIG_53, "28": RIG_28, "vnl": RIG_VNL, "hull": HULL}
RIG_KEYS = ("L1", "hitch_offset", "L2", "max_steer")


@dataclass
class RigMixture:
    """Duck-types lofisim ParamRanges.sample. Per env: around the provisional 53 ft rig, the 28 ft rig, the VNL
    53 ft rig, or uniform over the hull of all, with probabilities `weights` (order of RIGS)."""
    weights: tuple = (0.1, 0.2, 0.5, 0.2)  # centred on the calibrated VNL rig; the others for robustness
    steer_rate_norm: tuple = (0.5, 0.6)  # normalized/s
    creep_rev: tuple = (0.8, 1.5)
    creep_fwd: tuple = (0.8, 1.5)
    speed_tau: tuple = (0.4, 1.0)
    accel_max: tuple = (0.6, 1.2)
    shift_delay: tuple = (0.5, 2.0)

    @classmethod
    def only(cls, which, **kw):
        return cls(weights=tuple(float(k == which) for k in RIGS), **kw)

    def sample(self, n, device, gen=None):
        def u(lo_hi):
            lo, hi = (torch.as_tensor(v, device=device, dtype=torch.float32) for v in lo_hi)
            return lo + (hi - lo) * torch.rand(n, device=device, generator=gen)
        w = torch.tensor(self.weights, dtype=torch.float32, device=device)
        pick = torch.multinomial(w / w.sum(), n, replacement=True, generator=gen)
        out = {}
        for k in RIG_KEYS:
            opts = torch.stack([u(r[k]) for r in RIGS.values()], -1)
            out[k] = opts.gather(1, pick[:, None])[:, 0]
        out["steer_rate"] = u(self.steer_rate_norm) * out["max_steer"]
        for k in ("creep_rev", "creep_fwd", "speed_tau", "accel_max", "shift_delay"):
            out[k] = u(getattr(self, k))
        return Params(**out)


def rig_obs(p: Params):
    """(B, 4) raw SI rig parameters appended to the observation: L1, hitch_offset, L2, max_steer."""
    return torch.stack([p.L1, p.hitch_offset, p.L2, p.max_steer], -1)
