"""deploy.fake_server end to end: the unchanged tools (status, record via the hub, virtual anchor, expert) run against
it through the CDL_*_PORT variables. Every port is a free high port; the game's 45890-45899 are never touched."""
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

from ats_bridge import ports
from ats_bridge.geometry import rig_params
from ats_bridge.recorder import load
from deploy.input_client import InputClient, InputError

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "scenarios/alley_dock_v1_vnl56.yaml"
GAME = range(45890, 45900)
SPEED = 6.0
POSE = (1500.0, -800.0, 30.0, 0.0)  # world x, z, yaw deg, hitch deg


def free_ports(n):
    socks, out = [], []
    while len(out) < n:
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        socks.append(s)
        p = s.getsockname()[1]
        if p not in GAME:
            out.append(p)
    for s in socks:
        s.close()
    return out


def wait_port(port, proc, timeout=20.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if proc.poll() is not None:
            raise RuntimeError(f"fake_server exited: {proc.stdout.read()}")
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
            return
        except OSError:
            time.sleep(0.1)
    raise TimeoutError(port)


@pytest.fixture(scope="module")
def fake(tmp_path_factory):
    tel, inp, hub, share, ctl = free_ports(5)
    env = {k: v for k, v in os.environ.items() if not k.startswith("CDL_")}
    env |= {"CDL_TELEMETRY_PORT": str(tel), "CDL_INPUT_PORT": str(inp), "CDL_HUB_PORT": str(hub),
            "CDL_SHARE_PORT": str(share), "CDL_CONTROL_PORT": str(ctl), "PYTHONUNBUFFERED": "1"}
    assert not {tel, inp, hub, share, ctl} & set(GAME)
    proc = subprocess.Popen([sys.executable, "-m", "deploy.fake_server", "--telemetry-port", str(tel),
                             "--input-port", str(inp), "--control-port", str(ctl), "--rig", str(BASE),
                             "--pose", ",".join(map(str, POSE)), "--speed", str(SPEED), "--quiet"],
                            cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        wait_port(ctl, proc)
        yield {"env": env, "tel": tel, "inp": inp, "hub": hub, "ctl": ctl, "tmp": tmp_path_factory.mktemp("fake")}
    finally:
        proc.terminate()
        try:
            proc.wait(5)
        except subprocess.TimeoutExpired:
            proc.kill()


def run(fake, *args, timeout=120):
    return subprocess.run([sys.executable, "-m", *args], cwd=ROOT, env=fake["env"], capture_output=True, text=True,
                          timeout=timeout, check=False)


def ctl(fake, **msg):
    with socket.create_connection(("127.0.0.1", fake["ctl"]), timeout=2) as s:
        s.sendall(json.dumps(msg).encode() + b"\n")
        return json.loads(s.makefile("rb").readline())


def test_ports_env(monkeypatch):
    for k in list(os.environ):
        if k.startswith("CDL_"):
            monkeypatch.delenv(k)
    assert (ports.telemetry_port(), ports.input_port(), ports.hub_port(), ports.share_port()) == \
        (45890, 45891, 45892, 45893)
    monkeypatch.setenv("CDL_TELEMETRY_PORT", "46890")
    assert (ports.telemetry_port(), ports.input_port(), ports.hub_port(), ports.share_port(),
            ports.control_port()) == (46890, 45891, 46892, 46893, 46899)  # the hub follows telemetry, never the game
    monkeypatch.delenv("CDL_TELEMETRY_PORT")
    monkeypatch.setenv("CDL_PORT_BASE", "47000")
    monkeypatch.setenv("CDL_HUB_PORT", "47100")
    assert (ports.telemetry_port(), ports.input_port(), ports.hub_port(), ports.share_port()) == \
        (47000, 47001, 47100, 47003)


def test_status(fake):
    r = run(fake, "deploy.ats_driver", "status")
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert out["plugin"]["fake"] and out["plugin"]["inputs"] == 21 and out["plugin"]["state"] == "disarmed"
    t = out["truck"]
    assert t["trailer"] and t["parking"] and abs(t["x"] - POSE[0]) < 0.05 and abs(t["z"] - POSE[1]) < 0.05
    assert abs(t["yaw_deg"] - POSE[2]) < 0.2 and abs(t["hitch_deg"]) < 0.2


def test_record_through_hub(fake):
    hub = subprocess.Popen([sys.executable, "-m", "ats_bridge.hub"], cwd=ROOT, env=fake["env"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        wait_port(fake["hub"], hub)
        out = fake["tmp"] / "rec"
        r = run(fake, "ats_bridge", "record", "--seconds", "1", "--out", str(out), timeout=60)
        assert r.returncode == 0, r.stderr
    finally:
        hub.terminate()
        hub.wait(5)
    files = list(out.glob("*/attempt_001.parquet"))
    assert len(files) == 1
    t, meta = load(files[0])
    assert t.num_rows > 100 and "fake_server" in meta["hello"]["game_name"]
    rp = rig_params(meta["configs"])
    spec = yaml.safe_load(BASE.read_text())["rig"]
    assert abs(rp["L1"] - spec["tractor"]["L1"]) < 1e-6 and abs(rp["L2"] - spec["trailer"]["L2"]) < 1e-6
    assert abs(rp["hitch_offset"] - spec["tractor"]["hitch_offset"]) < 1e-6
    sim = t.column("sim_us").to_pylist()
    assert sim[-1] - sim[0] > 0.8e6 * SPEED * 0.5  # game time runs at --speed


def test_plugin_protocol(fake):
    with InputClient(port=fake["inp"]) as c:
        ctl(fake, cmd="pause")
        time.sleep(0.6)
        with pytest.raises(InputError, match="not polling"):
            c.arm()
        ctl(fake, cmd="unpause")
        ctl(fake, cmd="focus", value=False)
        time.sleep(0.6)
        with pytest.raises(InputError, match="not polling"):
            c.arm()
        ctl(fake, cmd="focus", value=True)
        time.sleep(0.2)
        c.arm(steer=False)
        assert c.status()["state"] == "armed"
        for _ in range(4):  # queued (0.2.2): up to 4 presses wait behind the one being held
            assert c._ask("pressed", cmd="press", input="j_up")["t"] == "pressed"
        with pytest.raises(InputError, match="busy"):  # a full queue is refused, retryable
            for _ in range(3):
                c.press("j_up")
        time.sleep(0.5)  # no ping: the 200 ms watchdog ends the session
        c.ping()
        assert any(m.get("error") == "not armed by this client" for m in [c.recv(1.0)] if m)
        assert c.status()["state"] == "disarmed"


def test_anchor_and_expert(fake):
    tmp = fake["tmp"]
    r = run(fake, "deploy.virtual", "anchor", "--yard-confirmed", "--scenario", str(BASE), "--out", str(tmp))
    assert r.returncode == 0, r.stdout + r.stderr
    spec_path = next(tmp.glob("*_virtual_*.yaml"))
    spec = yaml.safe_load(spec_path.read_text())
    assert spec["virtual"]["anchor_world"]["x"] == pytest.approx(POSE[0], abs=0.05)
    spec["failure"]["time_limit_s"] = 35.0  # game seconds: enough for C1, keeps the test short
    spec_path.write_text(yaml.safe_dump(spec, sort_keys=False))
    r = run(fake, "deploy.expert", "--scenario", str(spec_path), "--attempts", "1", "--yard-confirmed",
            "--out", str(tmp / "deploy"), timeout=180)
    assert r.returncode == 0, r.stdout + r.stderr
    res = json.loads(next((tmp / "deploy").glob("expert_*/attempt_001.json")).read_text())
    assert res["outcome"] in ("success", "timeout") and "abort" not in res
    assert "C1" in [c["id"] for c in res["checkpoints"]], res
    st = ctl(fake, cmd="state")
    assert st["parking"] and st["v"] == 0.0 and st["plugin"] == "disarmed"
