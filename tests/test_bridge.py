import math
import socket
import subprocess
import sys
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from ats_bridge.client import stream
from ats_bridge.geometry import hitch, local_to_world, rig_params, wrap
from ats_bridge.recorder import flatten

B = Path(__file__).resolve().parents[1] / "plugin/build"
LIB = next((p for p in (B / "cdl_telemetry.dylib", B / "cdl_telemetry.so") if p.exists()), None)
needs = pytest.mark.skipif(LIB is None, reason="plugin not built")


@pytest.fixture
def free_port():
    """Skip while ATS (or anything else) owns the plugin port. Binds only; never connects to a live game."""
    with socket.socket() as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", 45890))
        except OSError:
            pytest.skip("port 45890 in use (is ATS running?)")


@pytest.fixture
def host(free_port):
    p = subprocess.Popen([B / "fake_host", LIB, "6"])
    yield p
    p.kill()
    p.wait()


def test_geometry():
    assert wrap(-math.pi) == pytest.approx(math.pi)
    assert hitch(3.1, -3.1) == pytest.approx(2 * math.pi - 6.2)
    # facing west: backward is east
    assert local_to_world(0, 0, math.pi / 2, 0, 1) == pytest.approx((1, 0))
    assert local_to_world(0, 0, math.pi / 2, 1, 0) == pytest.approx((0, -1))  # right is north


@needs
def test_plugin_stream_units_and_reconnect(host):
    for _ in range(2):  # reconnect must replay hello and configs
        configs, frames, hello = {}, [], None
        gen = stream()
        for m in gen:
            if m["t"] == "hello":
                hello = m
            elif m["t"] == "config":
                configs[m["id"]] = m["attrs"]
            elif m["t"] == "frame":
                frames.append(m)
            if len(frames) == 30:
                break
        gen.close()
        assert hello["game_name"] == 'Fake "ATS"' and hello["unavailable"] == ["truck.adblue"]
        assert rig_params(configs) == pytest.approx(
            {"L1": 6, "hitch_offset": 1, "L2": 12, "tractor_rear_z": 3, "trailer_axle_z": 6})
        r = flatten(frames[-1])
        assert r["truck.world.placement.yaw"] == pytest.approx(math.pi / 2)
        assert r["hitch"] == pytest.approx(math.pi / 4)
        assert r["truck.local.velocity.angular.y"] == pytest.approx(math.pi)
        assert r["truck.wheel.steering.0"] == pytest.approx(0.1 * math.pi, rel=1e-5)
        assert r["truck.engine.rpm"] is None and r["truck.engine.gear"] == -1
        assert "truck.wheel.steering.2" not in r
        assert [f["seq"] for f in frames] == list(range(frames[0]["seq"], frames[0]["seq"] + 30))
        assert not r["paused"]


@needs
def test_record_report_plot(host, tmp_path):
    run = [sys.executable, "-m", "ats_bridge"]
    subprocess.run([*run, "record", "--seconds", "1", "--out", tmp_path], check=True, timeout=15)
    (f,) = tmp_path.rglob("*.parquet")
    assert 50 < pq.ParquetFile(f).metadata.num_rows < 70
    subprocess.run([*run, "report", f], check=True, timeout=30)
    subprocess.run([*run, "plot", f], check=True, timeout=60)
    assert f.with_suffix(".png").exists()
    assert host.poll() is None or host.returncode == 0


@needs
def test_clean_shutdown_with_client(free_port):
    p = subprocess.Popen([B / "fake_host", LIB, "1"])
    try:
        list(stream())
        assert p.wait(timeout=5) == 0
    finally:
        p.kill()


def test_six_wheel_lift_offset_is_not_a_pose():
    r = flatten({"t": "frame", "ch": {"truck.wheel.lift.offset": [0, 1, 2, 3, 4, 5]}})
    assert r["truck.wheel.lift.offset.5"] == 5 and "truck.wheel.lift.offset.yaw" not in r
