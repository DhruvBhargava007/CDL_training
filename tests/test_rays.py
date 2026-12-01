"""lofisim.rays: ray clearances and the nearest obstacle against brute force."""
import torch

from lofisim import kinematics as K
from lofisim import rays as RY
from lofisim import scenario as S


def brute_ray(o, d, rects, circles, poly, step=0.01, far=RY.RAY_MAX + 0.5):
    t = torch.arange(0, far, step)
    p = o + t[:, None] * d
    bad = ~S.in_polygon(p, poly)
    if rects.shape[0]:
        bad |= S.point_rect_distance(p, rects).amin(0) <= 0
    if circles.shape[0]:
        bad |= ((p[:, None] - circles[:, :2]).norm(dim=-1) <= circles[:, 2]).any(-1)
    i = torch.nonzero(bad).flatten()
    return float(t[i[0]]) if i.numel() else float("inf")


def setup(seed):
    g = torch.Generator().manual_seed(seed)
    poly = torch.tensor([[-25.0, -20], [50, -20], [50, 40], [10, 45], [-25, 40]])
    n = 64
    st = torch.rand(n, 6, generator=g) * torch.tensor([60., 50, 6.28, 1.2, 0, 0]) - torch.tensor([20., 15, 3.14, .6, 0, 0])
    p = K.ParamRanges.nominal(S.load_scenario().spec["rig"]).sample(n, "cpu")
    sc = S.load_scenario()
    rects = sc.rects(st, p)
    obs = torch.rand(6, 5, generator=g) * torch.tensor([70., 60, 6.28, 6, 2]) + torch.tensor([-25., -20, -3.14, .5, .3])
    circ = torch.rand(4, 3, generator=g) * torch.tensor([70., 60, 1]) + torch.tensor([-25., -20, .2])
    return rects, obs, circ, poly


def test_rays_match_brute_force():
    rects, obs, circ, poly = setup(0)
    t = RY.ray_distances(rects, obs, circ, poly)
    o, d = RY.ray_origins(rects)
    n_hit = 0
    for b in range(rects.shape[0]):
        for k in range(12):
            bf = brute_ray(o[b, k], d[b, k], obs, circ, poly)
            got = float(t[b, k])
            if bf <= RY.RAY_MAX:
                n_hit += 1
                assert abs(min(got, 99) - bf) < 0.03, (b, k, got, bf)
            else:
                assert got > RY.RAY_MAX - 0.03, (b, k, got, bf)
    assert n_hit > 100


def test_per_env_obstacles_and_features():
    rects, obs, circ, poly = setup(1)
    B = rects.shape[0]
    shared = RY.ray_features(rects, obs, circ, poly, RY.canonical_box_frame)
    per = RY.ray_features(rects, obs[None].expand(B, -1, -1), circ[None].expand(B, -1, -1),
                          poly[None].expand(B, -1, -1), RY.canonical_box_frame)
    assert shared.shape == (B, len(RY.RAY_KEYS)) and torch.allclose(shared, per, atol=1e-5)
    assert float(shared[:, :12].min()) >= 0 and float(shared[:, :12].max()) <= 1
    none = RY.ray_features(rects, torch.zeros(0, 5), torch.zeros(0, 3), poly, RY.canonical_box_frame)
    assert torch.equal(none[:, 12:15], torch.zeros(B, 3)) and torch.equal(none[:, 15], torch.ones(B))


def test_nearest_obstacle_brute_force():
    rects, obs, circ, _ = setup(2)
    pt, dist, side = RY.nearest_obstacle(rects, obs, circ)
    c, yaw, hl = rects[..., :2], rects[..., 2], rects[..., 3]
    f = K.fwd(yaw)
    for b in range(rects.shape[0]):
        rear = c[b, 1] - hl[b, 1] * f[b, 1]
        king = c[b, 1] + hl[b, 1] * f[b, 1]
        front = c[b, 0] + hl[b, 0] * f[b, 0]
        sp = torch.cat([rear + (king - rear) * torch.linspace(0, 1, 5)[:, None],
                        king + (front - king) * torch.linspace(0, 1, 5)[1:, None]])
        d = torch.minimum(S.point_rect_distance(sp, obs).amin(), ((sp[:, None] - circ[:, :2]).norm(dim=-1) -
                                                                  circ[:, 2]).clamp(min=0).amin())
        assert abs(float(d) - float(dist[b])) < 1e-3
        # the point is on an obstacle boundary (or inside) and at that distance from the spine
        assert abs(float((sp - pt[b]).norm(dim=-1).min()) - float(dist[b])) < 1e-3
        lft = K.left(yaw[b, 1])
        assert float(side[b]) == float(torch.sign(((pt[b] - c[b, 1]) * lft).sum()))
