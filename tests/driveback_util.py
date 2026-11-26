"""Drive-back cases in the fake ATS: start the rig at poses taken from planner episodes, drive back to C0 or to a
checkpoint pose. Used by tests/test_autopilot.py (and for the success-rate report)."""
import copy

import torch

from ats_bridge.scorer import load_scenario
from deploy.ats_driver import truck_state
from deploy.dock import DockObs, driver_config
from deploy.fake_ats import FakeATS
from deploy.reposition import RepositionConfig, Target, reposition
from deploy.virtual import anchor, geofence, to_world
from lofisim import DockEnv, ParamRanges
from lofisim import planner as P

BASE = load_scenario("scenarios/alley_dock_v1.yaml")
RIGS = {"yaml": None, "vnl_53ft": {"L1": 4.997, "hitch_offset": 0.384, "L2": 11.814, "max_steer": 0.698}}


def rig_spec(rig):
    spec = copy.deepcopy(BASE)
    if rig:
        spec["rig"]["tractor"].update(L1=rig["L1"], hitch_offset=rig["hitch_offset"])
        spec["rig"]["trailer"]["L2"] = rig["L2"]
        spec["rig"]["max_steer"] = rig["max_steer"]
    return spec


def cases(rig, n_env=4, seed=0, per_env=3):
    """[(scenario-frame tractor state (4,), target name, tractor pose of the target or None)]."""
    spec = rig_spec(rig)
    env = DockEnv(n_env, scenario=spec, ranges=ParamRanges.nominal(spec["rig"]), start_noise=(1., .05, .05),
                  seed=seed)
    o = P.run(env, record=True)
    S, g, out = o["states"], torch.Generator().manual_seed(seed), []
    for i in range(n_env):
        moved = ((S[:, i, :2] - S[-1, i, :2]).norm(dim=-1) > 0).nonzero()
        T = int(moved.max()) if len(moved) else len(S) - 1
        out.append((S[T, i, :4].tolist(), "C0", None))  # end of the attempt (in the box) -> C0
        for c in (1, 2)[:per_env - 1]:
            k = int(torch.randint(T // 3, T + 1, (1,), generator=g))
            out.append((S[k, i, :4].tolist(), f"C{c}", env.snap_state[i, c, :4].tolist()))
    return spec, out


def run_case(spec0, pose, name, tractor, cfg=None):
    cfg = cfg or RepositionConfig()
    r = spec0["rig"]
    kw = {"L1": r["tractor"]["L1"], "hitch_offset": r["tractor"]["hitch_offset"], "L2": r["trailer"]["L2"],
          "max_steer": r["max_steer"]}
    w = FakeATS(**kw)
    spec = anchor(spec0, truck_state(w.tel.row, w.tel.configs), w.tel.configs, "t", max_steer=r["max_steer"])
    o = spec["world_origin"]
    x, z = to_world((o["x"], o["z"], o["yaw"]), *pose[:2])
    w.state = torch.tensor([[x, z, pose[2] + o["yaw"], pose[3], 0.0, 0.0]])
    w.parking = False
    w.sleep(0.1)
    d = w.driver(driver_config(spec), show=lambda *_: None)
    d.anchor = geofence(spec)[0]
    d.arm()
    ctx = DockObs(spec, w.tel.configs)
    p = ctx.env.params
    tgt = Target.start(ctx.spec, p) if tractor is None else Target.from_tractor(*tractor, p, name)
    try:
        res = reposition(d, ctx, tgt, cfg, show=lambda *_: None)
    finally:
        d.close()
    return res
