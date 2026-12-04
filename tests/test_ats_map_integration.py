"""ats_map against the installed game (read-only). Skipped unless CDL_ATS_DIR points at the ATS install
(the folder with base_map.scs), e.g.
    CDL_ATS_DIR="$HOME/Library/Application Support/Steam/steamapps/common/American Truck Simulator" \\
        uv run pytest tests/test_ats_map_integration.py
Expected values are from ATS 1.62.2.2."""
import math
import os
from pathlib import Path

import pytest

ATS = os.environ.get("CDL_ATS_DIR")
pytestmark = pytest.mark.skipif(not ATS or not (Path(ATS) / "base_map.scs").exists(),
                                reason="set CDL_ATS_DIR to the ATS install to run")


@pytest.fixture(scope="module")
def fs():
    from ats_map.hashfs import FileSystem
    f = FileSystem.from_game_dir(ATS)
    yield f
    f.close()


def test_version_and_listing(fs):
    assert b"application: ats" in fs.read("version.sii")
    assert "usa.mbd" in fs.listdir("map")[1]


def test_academy_factory_frenzy(fs):
    from ats_map.extract import extract
    ex = extract(fs, 1763, 2340, 120, "academy/midwest_town", "training_course")
    assert not [n for n in ex.notes if "not found" in n]
    slots = [s for s in ex.slots if s.kind == "academy_parking"]
    assert len(slots) == 1
    s = slots[0]
    assert math.dist(s.center, (1750.8, 2300.8)) < 1.0
    assert (s.length, s.width) == pytest.approx((29.0, 7.5), abs=0.1)
    assert sum(1 for o in ex.obstacles if o.type == "circle") > 50  # the lesson's cones


def test_academy_start_matches_spawn(fs):
    """The lesson's `start` camera lands where telemetry saw the truck spawn (~1763, 2422)."""
    from ats_map.scenes import find_lesson, place_lesson
    from ats_map.sectors import CAMERA_POINT, MapData
    md = MapData(fs, "academy/midwest_town").load_near(1763, 2400, 300)
    placed, _ = place_lesson(fs, find_lesson(fs, "training_course"), md.items, md.nodes)
    starts = [ps.node_world(it.data["node"]) for root in placed for ps in root.walk() for it in ps.scene.items
              if it.type == CAMERA_POINT and it.data.get("tags") == ["start"]]
    assert starts and math.dist(starts[0][:2], (1763.0, 2422.0)) < 10.0


def test_depot_docks(fs):
    from ats_map.extract import extract
    ex = extract(fs, 2185, -13890, 110, "usa")
    kinds = [s.kind for s in ex.slots if "ut_general_warehouse_big" in s.source]
    assert len(kinds) == 9 and kinds.count("unload_medium") == 2
    assert any("map polygon dark" in o.label for o in ex.obstacles)  # the warehouse
