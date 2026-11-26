# Steering-injection spike (Phase 8)

`cdl_input` is a separate plugin that offers ATS a virtual steering device. It stays silent until a
client arms it. Commands are left-positive in [-1, 1]; executed = lam*expert + (1-lam)*human.

**v2 (0.2.0):** the semantical device `cdl_steer_sem` now has 17 inputs, one per game mix (names verified
in the ATS 1.62 `controls_osx.sii`): `steering` (float), `aforward`, `abackward` (float 0..1), and the bools
`parkingbrake gearreverse geardrive gear0 quicksave quickload pause activate back j_up j_down j_left j_right
menu`. Each input is claimed separately and is **silent until commanded**, so the keyboard keeps every input
the client does not drive. If the game refuses the 17-input device, the plugin falls back to steering only
(`status.inputs` = 1). The generic device is unchanged (steering only). The same library also implements a
minimal telemetry client (`truck.speed`, `truck.brake.parking`, `truck.engine.gear`, pause events) used only by
the fail-safe below. Value ranges and the meaning of `abackward` are **not documented by SCS**: in the
"automatic" transmission it should be the brake; in "arcade" it also reverses. Use automatic.

## What SDK 1.16 establishes
Paths are under `plugin/third_party/scs_sdk_1_16/`.

| Question | Evidence |
|---|---|
| Two device types | generic is "bindable in the game UI" (`include/scssdk_input_device.h:24-26`); semantical inputs "map directly to mixes with the same name", with no binding UI (`:29-35`) |
| Can semantical drive steering? | **Not established.** Only a subset of mixes is supported, and the test is whether a fresh `controls.sii` references `semantical.<mixname>?0` (`:38-40`). The only example is the boolean `light` (`examples/input_semantical/input_semantical.cpp:58-62`) |
| Steering input name | **Not in the SDK.** Input headers list no mixes; `amtrucks/scssdk_input_ats.h` has version constants only. We register `steering`, a hypothesis |
| Generic name | Ours to choose: lower-case letters, digits, underscore (`scssdk_input_device.h:57-64`). Device `cdl_steer`, input `steering`. The user must bind it |
| Value type | bool or float (`:78-85`); steering uses float |
| Range | **Not stated for input.** The generic example sweeps 0 to 1 only (`examples/input/input.cpp:118-133`). Telemetry steering is <-1;1> (`include/common/scssdk_telemetry_truck_common_channels.h:150`, `:192`). We send [-1, 1] |
| Sign | **Not stated for input.** Telemetry is counterclockwise-positive, keyboard right = -1 (`:152-155`). `--invert` flips what we send |
| Timing | Input is processed at the start of each rendering frame (`readme.txt:63`); the callback is on the main thread, repeated until not_found (`include/scssdk_input_event.h:53-60`), and only while the device is active (`scssdk_input_device.h:163-166`) |
| Registration | Only from `scs_input_init`; freed before shutdown (`scssdk_input_device.h:176-177`) |
| Intended use | "additional button boxes"; no hot-plugging (`readme.txt:55`). Analog driving is not promised |

Both devices register at once, so one install tests both routes (`--route`). A registration success
does not show that the mix exists or that it drives steering. Only telemetry can show that.

## Safety behaviour
- **Disarmed:** no events at all, so the keyboard should be unaffected (confirm in game).
- **Arming** needs the game to be polling the chosen device, and fades in over 0.3 s.
- **Expert stale > 200 ms, human fresh:** lam fades to 0 in 0.3 s; human passes through.
- **Human stale, disconnect or disarm:** everything fades to neutral, the plugin sends one 0, goes
  silent and needs a new arm. A stale gap shorter than the full fade recovers; disconnect never does.
- **Device deactivated (pause or menu) while armed:** disarms; sends one 0 when polling resumes.
- Malformed, non-finite or unknown messages are rejected and do not feed the watchdog.
- Only the arming client can steer. Any client can disarm. Slew limit defaults to 4 full-scale
  units/s (`--slew 0` is off; minimum 0.5).
- Return to neutral can take up to 2 s at the minimum slew.
- **Pedals** (`aforward`, `abackward`): capped at `max_pedal` (arm option, default 0.5), rise limited to
  1/s, released at once. Each has its own 200 ms watchdog: when not sent it emits a single 0 and goes silent.
  When the steering watchdog fires, pedals are released immediately (they do not wait for the steering fade).
- **Buttons** are pulses: press (true), hold `ms` (arm `pulse_ms`, default 120), release (false), then silence.
  Time is counted over **active frames only** (a frame adds at most 1/30 s), and a pulse is always down for at
  least 2 active frames and then up for at least 2 active frames before the next press of the same button.
  **0.2.2:** a press during a pulse of the same button is **queued** (up to 4 waiting per button); the reply is
  `{"t":"pressed","input":..,"ahead":n}` (n pulses before it). Only a full queue is refused, with an error
  containing `busy` (retryable). A press is refused once the session has ended. Queued presses are discarded
  when the session ends (counted in `status.press_dropped`). `repeat: true` re-sends true every frame.
- **Session without steering** (`"steer": false`): the keyboard keeps steering; the watchdog is any valid
  message from the owner (`ping` counts). Silence for 200 ms releases everything and disarms.
- **All release** on disarm, disconnect, watchdog, device deactivation, telemetry pause and frame gaps.
- **Releases are never lost (0.2.2).** The plugin records the last value actually handed to the game per device
  and input (`seen`, kept even across a plugin re-init). Every frame the device is polled, a sweep sends 0 for
  every input that is not driven on purpose and whose `seen` value is non-zero, whatever the state (armed,
  disarmed, just re-activated). Because ATS ORs our inputs with the keyboard (`keyboard.lshift |
  semantical.gearup`), a value left at 1 blocks the user's key, so a 0 handed over while telemetry says the game
  is paused is treated as unconfirmed and sent again on the first frame after the game resumes. Status shows
  `seen_milli` (per input), `held` (driven on purpose), `pending_release` (still to be zeroed) and
  `all_released` (nothing held, nothing pending, every `seen` value 0).
- **Fail-safe park:** after a watchdog end or a lost client in a session that drove the pedals, the plugin
  does not brake (abackward may reverse in some modes). It waits up to 120 s for the truck to stand still
  (|speed| < 0.05 m/s for 0.3 s) and, only if telemetry says the parking brake is off (it is a toggle),
  pulses `parkingbrake` once and verifies it. A deliberate disarm does not park. `{"cmd":"park"}` asks for the
  same from any client (used by `python -m deploy.stop`). A new arm cancels a pending park. **If the truck
  keeps creeping at idle it never stops on its own: brake by hand.**

## Protocol
One JSON object per line on 127.0.0.1:45891.

    {"cmd":"arm","route":"semantical","invert":false,"slew":4}   route and the rest are optional
    {"human":0.1,"expert":-0.2,"lam":0.5}                        live; send at 60 Hz or more
    {"human":0.1}  or  {"expert":-0.2,"lam":0.5}                 partial; each has its own watchdog
    {"cmd":"constant","value":0.2}
    {"cmd":"sine","amp":0.2,"hz":0.1}
    {"cmd":"blend","human":0.0,"amp":0.2,"hz":0.1}               50/50, sine expert
    {"cmd":"ping"}                                               keeps scripted modes alive
    {"cmd":"disarm"} {"cmd":"status"} {"cmd":"subscribe"}        subscribe: per-frame "out" records

v2 additions (back-compatible; every v1 message behaves as before):

    {"cmd":"arm","steer":false,"max_pedal":0.3,"pulse_ms":120,"repeat":false}   pedals/buttons only
    {"human":0.1,"aforward":0.2,"abackward":0.0}                 any subset; each key has its own watchdog
    {"cmd":"press","input":"quickload","ms":150}                 reply {"t":"pressed"}; semantical session
    {"cmd":"release","input":"aforward"|"abackward"|"pedals"}
    {"cmd":"park"}                                               any client; see fail-safe park

0.2.2 `status` adds `seen_milli` (`{"semantical":{name:milli},"generic":{"steering":milli}}`), `held`,
`pending_release` (generic inputs prefixed `generic.`), `all_released`, `press_queue` ({button: waiting}) and
`press_dropped`. After a disarm, a client can poll `status` until `all_released` is true.

`status` adds `route`, `steer`, `inputs`, `pedals` (milli, -1 = not claimed), `buttons_down`, `park`
(`idle waiting pressed engaged timeout no_telemetry not_confirmed cancelled`) and `telemetry`
(`ok speed_milli parking gear`). `out` records add `aforward` and `abackward`.
CLI additions: `deploy.input_client pedal --aforward 0.1 --seconds 1`, `press quickload`, `park`.

## Build, test, install
From the repo root:

    cmake -S plugin/input -B plugin/input/build && cmake --build plugin/input/build
    uv run --no-sync pytest tests/test_input_plugin.py

With **ATS closed**: `plugin/input/install_mac.sh`. To remove, also with ATS closed:
`plugin/input/uninstall_mac.sh`. Neither touches the telemetry plugin or your profile.
Do not install while a steering study is being recorded.

Windows: the same CMake project builds `cdl_input.dll` (x64; not yet compiled there). Copy it to
`bin\win_x64\plugins`. The host tests are POSIX only.

## In-game test (keyboard only, about 15 minutes)
A keyboard is enough to test injection, not shared control: the plugin cannot read ATS's keyboard
steering, so "human" here is a number from the client. **A wheel is required later** for real
blending, wheel-to-road latency, feel and force feedback. Prefer a separate test profile: step 5
changes a binding.

Setup: quit ATS, install, start ATS, open a flat empty yard, parking brake on, engine on. Run ATS
windowed beside a Terminal at the repo root. Keep a second Terminal ready with
`uv run --no-sync python -m deploy.input_client disarm`.
`CLI` below means `uv run --no-sync python -m deploy.input_client`.
If ATS pauses when it loses focus, use `--delay 5` and click back into the game.

1. **Load.** Check `game.log.txt` for `[cdl_input]` lines. `register result 0` is success. Then
   `CLI status`: note `registered` and `polled` per route, in the cab, in menus and when unfocused.
2. **Idle.** Steer with the keyboard. It must feel exactly as before. If not, uninstall and stop.
3. **Semantical.** `CLI constant --value 0.2 --seconds 5 --delay 5`. Watch the wheel and
   `uv run --no-sync python -m ats_bridge live`. Pass: `truck.input.steering` is near +0.2 and the
   wheels turn **left**. Turned right: repeat with `--invert`. No change: the mix name or route is
   wrong, go to 5.
4. **Handback.** After the command ends, steering returns to 0 and the keyboard works. Repeat while
   holding A or D to see which source wins. Then run `CLI constant --value 0.2` and kill that
   Terminal process (`kill -9`): steering must fade to 0 within about 0.6 s.
5. **Generic, if 3 failed or for comparison.** In Options > Controls, look for "CDL Steering" and
   bind its axis to steering while `CLI sine --route generic --amp 0.8` runs. Record whether the
   device appears, whether it moves in that menu, and the axis mode offered. Repeat 3 and 4 with
   `--route generic`. Restore the binding afterwards.
6. **Range.** `--value` at 0, 0.25, 0.5, 1 and the negatives, 5 s each, `--slew 0`. Record input and
   effective steering. Look for dead zone, scaling, missing negative half, or clipping at 1.
7. **Smoothness.** `CLI sine --amp 0.3 --hz 0.1`, then `CLI blend --amp 0.4 --human 0.1`. Expect
   +-0.3, then -0.15 to +0.25. Look for steps, jitter or keyboard-like self-centring. Then repeat
   at idle creep in reverse, in an empty yard, foot ready to brake.
8. **Pause.** Pause while `sine` runs, then resume: the plugin must be disarmed and wheels centred.

Spike passes when: sign and range are known, sine and blend are smooth with no visible steps,
effective follows input predictably, handback always works, and latency meets the target.

## Latency plan
The plugin's `out` records, the client's `sent` records and telemetry's `wall_us` all use this
machine's wall clock, so no clock alignment is needed. Keep FPS fixed and note it.

1. Terminal 1: `uv run --no-sync python -m ats_bridge record --seconds 70`
2. Terminal 2: `CLI step --amp 0.3 --hold 1 --seconds 60 --slew 0 --delay 5 --log out.jsonl`
3. For each of the ~60 edges take the first sample past half way between levels:
   - `sent.wall_us` to first `out`: socket + wait for the input frame (about 0 to 1 frame).
   - `out` to `truck.input.steering`: game input path.
   - `truck.input.steering` to `truck.effective.steering`: game filtering (also take 10-90% rise).
   - `truck.effective.steering` to `truck.wheel.steering`, left and right combined.
4. Report median, p95 and max per stage and the sum. The fade on arming affects the first second;
   drop it. Check with a 0.2 Hz sine by cross-correlating out with input and with effective.

Resolution is limited: telemetry `wall_us` is stamped at physics-frame end, and physics runs up to
one step ahead of rendering (`readme.txt:63`), so a stage shorter than a frame can look like zero
or negative. Treat sub-frame differences as noise. Use `paused`, `dropped` and `seq` in telemetry
to discard bad edges. This excludes the wheel and display. The 50 ms wheel-to-road target needs
the wheel: add the SDL read timestamp to each human sample, or film wheel and screen at 240 fps.

## Unknown until tested in ATS
Whether `steering` is a valid mix; sign and range; whether a silent device leaves the keyboard alone
and whether a final 0 is released or held; who wins when both act; whether a semantical device
changes the detected controller type; whether either route gets speed-sensitive or keyboard-style
filtering; whether devices are polled when paused or unfocused.
