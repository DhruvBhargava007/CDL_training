# Calibration results

## Volvo VNL + 53 ft tri-axle dry van (`scs_box.dry_53_3ax`, 18.8 t), ATS 1.62.2.2s, 2026-11-25
Data: autopilot drives through the input plugin (rate steering, ~1 m/s).
- Fit: `data/calibration/plugin_20261125_235236_bighitch` (193 s, 130 m, 11 direction changes, hitch -31..+32 deg, steering +-0.79).
- Held out (whole file): `data/calibration/plugin_20261125_233809` (100 s, hitch -8..+5 deg).
- Full report: `data/calibration/vnl_dry53_fit.json`. Reproduce: `python -m calibration <fit file> <held-out file>`.

| parameter | config events | fitted (+-1 sigma) |
|---|---|---|
| L1 (tractor wheelbase) | 4.964 m | 4.997 +- 0.012 m |
| hitch offset (ahead of rear axle) | 0.383 m | 0.384 +- 0.001 m |
| L2 (kingpin to trailer axle group) | 11.762 m (mean of 3 axles) | 11.814 +- 0.034 m |
| max bicycle steer | | 0.698 rad (effective steering 1.0) |
| speed gain | | 0.994 |

Held-out 5 s replay RMSE: tractor 6.4 cm, trailer 6.6 cm, hitch 0.18 deg (forward 2.6 cm, reverse 9.0 cm,
direction change 12.6 cm on 1 window). Phase 4 exit criteria (< 0.3 m, < 3 deg): **met** for this rig.
Caveats: one rig, one session, flat lot; overhangs/body lengths still come from the YAML; tri-axle scrub is
absorbed into the effective L2.
