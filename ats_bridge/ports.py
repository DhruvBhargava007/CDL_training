"""Local TCP/UDP ports of the ATS plugins and our helpers, overridable by environment variables.

Defaults are the real game's ports, so nothing changes unless a variable is set. The overrides exist so that every
tool can talk to `python -m deploy.fake_server` (or a test) instead of ATS:

    CDL_PORT_BASE=46890    telemetry 46890, input 46891, hub 46892, display feed 46893, fake-server control 46899
    CDL_TELEMETRY_PORT     telemetry plugin (default 45890)
    CDL_INPUT_PORT         input plugin (default 45891)
    CDL_HUB_PORT           ats_bridge.hub (default 45892, or telemetry + 2 when CDL_TELEMETRY_PORT is set)
    CDL_SHARE_PORT         UDP display feed for deploy.inputs_view (default 45893, or telemetry + 3)
    CDL_CONTROL_PORT       deploy.fake_server control channel (default 45899, or telemetry + 9)

An individual variable wins over CDL_PORT_BASE. Values are read at call time, so tests can set them per test.
"""
import os

HOST = "127.0.0.1"
TELEMETRY, INPUT, HUB, SHARE, CONTROL = 45890, 45891, 45892, 45893, 45899
_OFFSET = {"TELEMETRY": 0, "INPUT": 1, "HUB": 2, "SHARE": 3, "CONTROL": 9}


def _env(name):
    v = os.environ.get(name, "").strip()
    if not v:
        return None
    p = int(v)
    if not 0 < p < 65536:
        raise ValueError(f"{name}={v} is not a port")
    return p


def _port(kind, default):
    own = _env(f"CDL_{kind}_PORT")
    if own is not None:
        return own
    base = _env("CDL_PORT_BASE")
    if base is not None:
        return base + _OFFSET[kind]
    tel = _env("CDL_TELEMETRY_PORT")
    if tel is not None and kind in ("HUB", "SHARE", "CONTROL"):  # follow a moved telemetry port, never the game's
        return tel + _OFFSET[kind]
    return default


def telemetry_port() -> int:
    return _port("TELEMETRY", TELEMETRY)


def input_port() -> int:
    return _port("INPUT", INPUT)


def hub_port() -> int:
    return _port("HUB", HUB)


def share_port() -> int:
    return _port("SHARE", SHARE)


def control_port() -> int:
    return _port("CONTROL", CONTROL)


def overridden() -> bool:
    """True when any port variable is set (the tools are pointed away from the real game)."""
    return any(os.environ.get(f"CDL_{k}_PORT") for k in _OFFSET) or bool(os.environ.get("CDL_PORT_BASE"))
