"""Coach on the deployed task distribution: batched route tracker vs lofisim.route.Tracker, v5 session smoke."""
import math

import torch

from lofisim import kinematics as K
from lofisim.route import Tracker
from rl.coach.route_batch import BatchTracker, PathLibrary
from rl.rigs import RigMixture


def _path(x0, z0, yaw, n_fwd=120, n_rev=80, ds=0.25):
    """Forward straight then a reverse leg back along a gentle arc: (N, 7) = x, z, yaw, hitch, steer, dir, s."""
    rows, x, z, s = [], x0, z0, 0.0
    for i in range(n_fwd):
        rows.append([x, z, yaw, 0.0, 0.0, 1.0, s])
        x, z, s = x - ds * math.sin(yaw), z - ds * math.cos(yaw), s + ds
    for i in range(n_rev):
        yaw += 0.004
        x, z, s = x + ds * math.sin(yaw), z + ds * math.cos(yaw), s + ds
        rows.append([x, z, yaw, 0.0, 0.0, -1.0, s])
    return torch.tensor(rows)


def test_batch_tracker_matches_tracker():
    g = torch.Generator().manual_seed(0)
    B = 6
    params = RigMixture().sample(B, "cpu", g)
    names = list(params.__dataclass_fields__)
    prs = [{k: float(getattr(params, k)[b]) for k in names} for b in range(B)]
    paths = [_path(1.0 * b, 0.5 * b, 0.3 * b, 100 + 10 * b, 60 + 5 * b) for b in range(B)]
    ref = Tracker(paths, params)
    bt = BatchTracker(PathLibrary(paths, prs), B)
    bt.assign(torch.ones(B, dtype=torch.bool), torch.arange(B))
    state = torch.cat([torch.stack([p[0, :4] for p in paths]), torch.zeros(B, 2)], 1)
    state[:, 0] += 0.3  # start a little off the path
    for _ in range(3000):
        v = state[:, K.V].abs()
        coast = v * params.speed_tau + v * v / (2 * params.accel_max)
        s1, d1, f1 = ref.step(state, coast)
        s2, d2, f2 = bt.step(state, coast, params)
        assert torch.allclose(s1, s2, atol=1e-4) and torch.equal(d1, d2) and torch.equal(f1, f2)
        vt = torch.where(d1 > 0, params.creep_fwd, torch.where(d1 < 0, -params.creep_rev, torch.zeros(B)))
        for _ in range(2):
            state = K.advance(state, vt, s1, params, 0.05)
        if bool(f1.all()):
            break
    assert bool(f1.all())


def test_session_v5_smoke(tmp_path):
    """Tiny library (2 layouts, hand-made routes): route phase -> handoff -> dock phase; events and features."""
    import random

    from lofisim.slots import LayoutDist, base_spec, canonical_spec, sample_spec
    from rl.coach.features import FEATURE_KEYS
    from rl.coach.session_v5 import PopSimV5
    rng = random.Random(1)
    specs = [canonical_spec(sample_spec(rng, LayoutDist(), base_spec(), name=f"t{i}")) for i in range(2)]
    g = torch.Generator().manual_seed(1)
    params = RigMixture().sample(2, "cpu", g)
    names = list(params.__dataclass_fields__)
    eps = []
    for i, sp in enumerate(specs):
        x, z, yaw, _ = sp["start"]["tractor_rear_axle"] + [sp["start"]["tractor_yaw"], 0.0]
        # a short forward run that ends exactly at the set-up pose
        n = 40
        rows = [[x + (n - 1 - k) * 0.25 * math.sin(yaw), z + (n - 1 - k) * 0.25 * math.cos(yaw), yaw, 0.0, 0.0,
                 1.0, 0.25 * k] for k in range(n)]
        path = torch.tensor(rows)
        eps.append({"layout": i, "start": [*path[0, :4].tolist(), 0.0, 0.0],
                    "params": {k: float(getattr(params, k)[i]) for k in names}, "path": path})
    lib = ({"specs": specs, "episodes": eps}, eps)
    sim = PopSimV5(8, lambda o: torch.zeros(o.shape[0]), "indist", "cpu", 0, lib=lib)
    assert sim.routing.all()
    i_phase = FEATURE_KEYS.index("phase_route")
    saw_route = saw_hand = False
    for _ in range(300):
        c = sim.observe()
        saw_route |= bool((c["feats"][:, i_phase] == 1).any())
        saw_hand |= bool(sim._handoff_mask.any())
        out = sim.apply(torch.ones(8))
        assert out["info"]["time"].shape == (8,)
    assert saw_route and saw_hand and not sim.routing.all()
