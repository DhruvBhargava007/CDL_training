"""Debug top-down renderer."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from . import kinematics as K
from . import scenario as S


def render(sc, params, states, path, every=None, env_index=0):
    """states (T, 6) of one env -> PNG with ghost bodies and the axle paths. North is up."""
    states = states.detach()
    n = len(states)
    p = K.Params(**{f: getattr(params, f)[env_index].expand(n) for f in params.__dataclass_fields__})
    rects = sc.rects(states, p)
    cs = S.corners(rects).cpu()
    every = every or max(1, n // 12)
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.add_patch(plt.Polygon(sc.polygon.cpu(), fill=False, ec="0.3", lw=1.5))
    hw = sc.box_width / 2
    b = torch.stack([sc.box_center + a * sc.right + d * sc.into for a, d in
                     ((-hw, 0), (hw, 0), (hw, sc.box_depth), (-hw, sc.box_depth))]).cpu()
    ax.add_patch(plt.Polygon(b, fc="#e8f0e0", ec="none"))
    for c in sc.cones.cpu():
        ax.add_patch(plt.Circle(tuple(c.tolist()), sc.cone_radius, color="#d95f02"))
    for i in [*range(0, n - 1, every), n - 1]:
        last = i in (0, n - 1)
        for j, col in enumerate(("#1f5fa8", "#555555")):
            ax.add_patch(plt.Polygon(cs[i, j], fill=False, ec=col, lw=1.8 if last else .6, alpha=1 if last else .45))
    ax.plot(*states[:, :2].cpu().T, color="#1f5fa8", lw=1, label="tractor rear axle")
    ax.plot(*K.trailer_axle(states, p).cpu().T, color="#555555", lw=1, label="trailer axle")
    ax.set(aspect="equal", xlabel="x east (m)", ylabel="z south (m)")
    ax.autoscale_view()
    ax.invert_yaxis()
    ax.legend(loc="lower right")
    fig.savefig(path, dpi=110)
    plt.close(fig)
