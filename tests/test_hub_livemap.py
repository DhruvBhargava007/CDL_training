"""Telemetry hub fan-out and the live map's (headless) state updates."""
import json
import socket
import threading
import time

import pytest

from ats_bridge.client import stream
from ats_bridge.hub import Hub


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def fake_plugin(port, lines, ready):
    lst = socket.socket()
    lst.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    lst.bind(("127.0.0.1", port))
    lst.listen(1)
    ready.set()
    c, _ = lst.accept()
    with c, lst:
        for ln in lines[:2]:
            c.sendall((json.dumps(ln) + "\n").encode())
        time.sleep(0.5)  # clients join after hello + config
        for ln in lines[2:]:
            c.sendall((json.dumps(ln) + "\n").encode())
            time.sleep(0.005)
        time.sleep(0.3)


def test_hub_fans_out_with_hello_and_configs_replayed():
    up, lp = free_port(), free_port()
    lines = [{"t": "hello", "v": 1}, {"t": "config", "id": "truck", "attrs": {"a": 1}}]
    lines += [{"t": "frame", "seq": i, "ch": {}} for i in range(50)]
    ready = threading.Event()
    threading.Thread(target=fake_plugin, args=(up, lines, ready), daemon=True).start()
    ready.wait(2)
    hub = Hub(upstream=("127.0.0.1", up), listen=("127.0.0.1", lp), log=lambda *_: None)
    lst = hub.bind()
    threading.Thread(target=hub.serve, args=(lst,), daemon=True).start()
    time.sleep(0.25)
    got = [[], []]

    def client(i):
        for m in stream(port=lp, retry=False):
            got[i].append(m)
            if m.get("seq") == 49:
                return
    ts = [threading.Thread(target=client, args=(i,), daemon=True) for i in range(2)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(5)
    hub.running = False
    for g in got:
        assert [m["t"] for m in g[:2]] == ["hello", "config"]
        seqs = [m["seq"] for m in g if m["t"] == "frame"]
        assert seqs == list(range(seqs[0], 50)) and seqs[0] < 10  # in order, no gaps


def test_livemap_state_scores_a_recorded_dock():
    """Replays the in-game expert run (if present) through the map's State; it must see C3."""
    from pathlib import Path

    from ats_bridge.livemap import State
    from ats_bridge.recorder import load
    from ats_bridge.scorer import load_scenario
    runs = sorted(Path("data/deploy").glob("expert_20261126_113937/*.parquet"))
    spec_p = Path("scenarios/alley_dock_v1_vnl56_virtual_20261126_113924.yaml")
    if not runs or not spec_p.exists():
        pytest.skip("in-game run not on this machine")
    table, meta = load(runs[0])
    st = State(load_scenario(spec_p), "recover")
    for cid, attrs in meta["configs"].items():
        st.feed({"t": "config", "id": cid, "attrs": attrs})
    assert st.scorer is not None
    ids = []
    for row in table.to_pylist():
        st.row = row  # rows are already flat; feed the scorer as State.feed does
        ids += [e.get("id") for e in st.scorer.feed(row) if e["kind"] == "checkpoint"]
    assert "C3" in ids
