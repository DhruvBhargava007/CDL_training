"""Short-window open-loop replay and Levenberg-Marquardt fit."""
import numpy as np
import torch

from lofisim.kinematics import rk4

from .data import DT

NAMES = ("L1", "hitch_offset", "L2", "steer_gain", "steer_offset", "speed_gain")
HITCH_M = 8.0  # metres per radian: puts hitch residuals on the position scale


def replay(theta, w):
    """theta (P, 6), windows (W, T) -> predicted pose (P, W, T, 4). Inputs: measured speed and bicycle angle."""
    th = torch.as_tensor(np.atleast_2d(theta), dtype=torch.float64)
    d = {k: torch.as_tensor(v, dtype=torch.float64) for k, v in w.data.items()}
    L1, h, L2, g, o, sg = (th[:, i, None] for i in range(6))
    P, (W, T) = len(th), d["v"].shape
    hitch = d["tyaw"] - d["yaw"]
    pose = torch.stack((d["x"], d["z"], d["yaw"], hitch), -1)[:, 0].expand(P, W, 4)
    out = [pose]
    for i in range(T - 1):
        v0, v1 = sg * d["v"][:, i], sg * d["v"][:, i + 1]
        s0, s1 = g * d["steer"][:, i] + o, g * d["steer"][:, i + 1] + o
        pose = rk4(pose, v0, v1, s0, s1, DT, L1, h, L2)
        out.append(pose)
    return torch.stack(out, 2).numpy()


def residuals(theta, w):
    """(P, W, T, 7): tractor axle xz, kingpin xz, trailer axle xz, hitch. Trailer points use the configured body
    geometry; the fitted L2 only drives the rotation."""
    th = np.atleast_2d(theta)
    p = replay(th, w)
    h, y1, y2 = th[:, 1, None, None], p[..., 2], p[..., 2] + p[..., 3]
    kx, kz = p[..., 0] - h * np.sin(y1), p[..., 1] - h * np.cos(y1)
    L2 = w.rig["L2"]
    tx, tz = kx + L2 * np.sin(y2), kz + L2 * np.cos(y2)
    d = w.data
    hitch = p[..., 3] - (d["tyaw"] - d["yaw"])
    hitch = (hitch + np.pi) % (2 * np.pi) - np.pi
    return np.stack((p[..., 0] - d["x"], p[..., 1] - d["z"], kx - d["kx"], kz - d["kz"],
                     tx - d["tx"], tz - d["tz"], hitch), -1)


CLASSES = ("forward", "reverse", "direction_change")


def direction(w, eps=0.05):
    """(W,) class per window; a window that merely stops and goes on the same way keeps its direction."""
    f, r = (w.data["v"] > eps).any(1), (w.data["v"] < -eps).any(1)
    return np.where(f & r, 2, np.where(r, 1, 0))


def rmse(theta, w):
    """Overall RMSE plus one entry per direction class (None if that class has no windows)."""
    return _by_direction(residuals(theta, w)[0], direction(w))


def _by_direction(r, c):
    return _rmse(r) | {"by_direction": {n: _rmse(r[c == i]) if (c == i).any() else None
                                        for i, n in enumerate(CLASSES)}}


def _rmse(r):
    def pos(a, b): return float(np.sqrt((r[..., a] ** 2 + r[..., b] ** 2).mean()))
    return {"tractor_pos_m": pos(0, 1), "trailer_pos_m": pos(4, 5),
            "hitch_deg": float(np.degrees(np.sqrt((r[..., 6] ** 2).mean()))), "windows": len(r)}


def initial(w):
    return np.array([w.rig["L1"], w.rig["hitch_offset"], w.rig["L2"], 1., 0., 1.])


def fit(w, theta0=None, iters=30, fixed=("steer_gain",)):
    """Returns theta, sigma. steer_gain is fixed by default: with small angles it is confounded with L1."""
    theta = np.array(initial(w) if theta0 is None else theta0, float)
    free = [i for i, n in enumerate(NAMES) if n not in fixed]
    scale = np.array([1., .3, 1., .1, .01, .02])
    def res(t):
        r = residuals(t, w)
        r = r * np.array([1, 1, 1, 1, 1, 1, HITCH_M])
        return r.reshape(len(r), -1)
    lam, r = 1e-3, res(theta)[0]
    for _ in range(iters):
        eps = 1e-4
        batch = np.repeat(theta[None], len(free), 0)
        for j, i in enumerate(free):
            batch[j, i] += eps * scale[i]
        J = (res(batch) - r).T / eps
        A, g = J.T @ J, J.T @ r
        while lam < 1e8:
            step = -np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), g)
            new = theta.copy()
            new[free] += step * scale[free]
            rn = res(new)[0]
            if rn @ rn < r @ r:
                break
            lam *= 10
        else:
            break
        done = r @ r - rn @ rn < 1e-9 * (r @ r) + 1e-15
        theta, r, lam = new, rn, max(lam / 10, 1e-9)
        if done:
            break
    # samples in a window are strongly correlated, so count windows, not samples
    dof = max(1, len(w) * 7 - len(free))
    var = np.linalg.pinv(A) * (r @ r) / dof
    sigma = np.zeros(len(NAMES))
    sigma[free] = np.sqrt(np.diag(var)) * scale[free]
    return theta, sigma


def steering_response(w):
    """bicycle angle = max_steer * effective.steering (least squares), and the largest observed steering rate."""
    s, c = w.data["steer"].ravel(), w.data["cmd"].ravel()
    if (c @ c) / len(c) < 1e-4:
        return {"max_steer": None, "steer_rate_p99": None}
    rate = np.abs(np.diff(w.data["steer"], axis=1)) / DT
    k = float(c @ s / (c @ c))
    return {"max_steer": k, "steer_rms_resid": float(np.sqrt(((s - k * c) ** 2).mean())),
            "steer_rate_p99": float(np.percentile(rate, 99))}  # a lower bound on the limit


def split(w, frac=0.3, fold=2):
    """Held out: whole files if there are several. One file: every third block (2 windows long) of time, using only windows
    that lie inside a single block, so that train and held-out never overlap and both see each direction."""
    files = np.unique(w.file)
    if len(files) > 1:
        held = files[-max(1, round(frac * len(files))):]
        m = np.isin(w.file, held)
        return w.pick(~m), w.pick(m)
    length = (w.data["v"].shape[1] - 1) * DT
    block = 2 * length
    t = w.start - w.start.min()
    k = np.floor(t / block)
    inside = t + length <= (k + 1) * block + 1e-6
    return w.pick(inside & (k % 3 != fold)), w.pick(inside & (k % 3 == fold))


def cross_validate(w):
    """Single file: 3-fold over time blocks, pooled, so every direction present is predicted out of sample."""
    rs, cs = [], []
    for k in range(3):
        train, held = split(w, fold=k)
        if len(train) >= 2 and len(held):
            rs.append(residuals(fit(train)[0], held)[0])
            cs.append(direction(held))
    return _by_direction(np.concatenate(rs), np.concatenate(cs))


def calibrate(w):
    train, held = split(w)
    if len(train) < 2 or (len(held) < 1 and len(np.unique(w.file)) > 1):
        raise ValueError("too few windows to split into train and held-out")
    theta, sigma = fit(train)
    per_file = [fit(train.pick(train.file == f))[0] for f in np.unique(train.file)
                if (train.file == f).sum() >= 3]
    lo, hi = theta - 2 * sigma, theta + 2 * sigma
    if len(per_file) > 1:
        lo, hi = np.minimum(lo, np.min(per_file, 0)), np.maximum(hi, np.max(per_file, 0))
    single = len(np.unique(w.file)) == 1
    held_r = cross_validate(w) if single else rmse(theta, held)
    per_dir = {}
    dt = direction(train)
    for i, n in enumerate(CLASSES):
        if (dt == i).sum() >= 4:
            t, sg = fit(train.pick(dt == i))
            per_dir[n] = {"params": dict(zip(NAMES, t.tolist())), "sigma": dict(zip(NAMES, sg.tolist()))}
    return {"params": dict(zip(NAMES, theta.tolist())), "sigma": dict(zip(NAMES, sigma.tolist())),
            "config_initial": dict(zip(NAMES, initial(w).tolist())),
            "randomization_ranges": {n: [float(a), float(b)] for n, a, b in zip(NAMES, lo, hi)},
            "fit_by_direction": per_dir, "steering": steering_response(train), "rmse_train": rmse(theta, train), "rmse_held_out": held_r,
            "held_out_method": "3-fold time blocks" if single else "whole files",
            "rmse_all_config_only": rmse(initial(w), w),
            "meets_exit_criteria": held_r["tractor_pos_m"] < .3 and held_r["trailer_pos_m"] < .3
            and held_r["hitch_deg"] < 3}
