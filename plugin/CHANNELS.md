# Channels: findings

Full generated list: [CHANNEL_TABLE.md](CHANNEL_TABLE.md). Regenerate with `python plugin/tools/gen_channels.py`.
Status: names and types are from the SDK 1.16 headers. Core pose, speed, gear and steering channels were checked in ATS 1.62.2.2s (2026-11-24); other channels are not.

- World: x east, y up, z south. Local: x right, y up, z backward. Headings CCW; streamed in radians.
- `input.steering`, `effective.steering` and wheel steering are CCW-positive (left is positive).
- Placement arrays are `[x, y, z, yaw, pitch, roll]`. Parquet yaw and hitch are wrapped to (-pi, pi].
- `trailer.*` is trailer 0; its config event is `trailer.0`.
- The SDK does not report an update rate. Measure with `python -m ats_bridge report`.
- Transport is JSON lines on 127.0.0.1:45890, one client at a time. Absent channels are omitted.
- `telemetry_game_version` is the SDK's API version, not the game patch; the patch is in `hello.game_name`.
- Exception to SI: `truck.engine.rpm` stays in rpm. Config attributes are passed through unconverted.

## Measured (one macOS keyboard recording, `data/20261124_151045`, loaded 28 ft trailer, NOT 53 ft)
| item | result |
|---|---|
| unavailable channels | truck.hshifter.slot, truck.adblue.consumption.average |
| rate | fixed 60 Hz sim step, no sequence gaps; wall-clock bursts (p99 47 ms, max 124 ms), about 28 rendered fps |
| plugin to Python delay | p50 0.30 ms, p99 3.5 ms |
| stationary pose std | <= 0.2 mm |
| paused | stream continues, values freeze; before first unpause channels are absent |
| reload save | **not measured** |
| L1, hitch offset, L2 | 6.326, 0.123, 6.672 m (Western Star 5700XE) |
| steering | keyboard input jumps to +-1, effective ramps ~0.5/s; max bicycle angle 0.698 rad; left wheel -36/+44 deg |
| hitch | reached -105 and +96 deg with no game limit seen |
