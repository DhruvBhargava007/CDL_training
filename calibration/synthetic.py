"""Synthetic recorder logs from an integrator independent of lofisim: generalized velocities are solved
numerically from the raw no-slip constraints at three axles, with tiny steps."""
import math

import numpy as np

from ats_bridge.recorder import flatten, write


def _f(y):
    return np.array([-math.sin(y), -math.cos(y)])


def _points(q, L1, h, L2):
    x, z, y1, y2 = q
    r = np.array([x, z])
    return r + L1 * _f(y1), r, r + h * _f(y1) - L2 * _f(y2)


def qdot(q, v, steer, L1, h, L2):
    """Solve [rear longitudinal = v; rear, steered and trailer axle lateral = 0] for d(x, z, yaw1, yaw2)/dt."""
    eps, J = 1e-6, []
    for i in range(4):
        d = np.zeros(4)
        d[i] = eps
        hi, lo = _points(q + d, L1, h, L2), _points(q - d, L1, h, L2)
        J.append([(a - b) / (2 * eps) for a, b in zip(hi, lo)])
    def lat(y): return np.array([-math.cos(y), math.sin(y)])
    def row(pt, n): return [J[i][pt] @ n for i in range(4)]
    A = np.array([row(1, _f(q[2])), row(1, lat(q[2])), row(0, lat(q[2] + steer)), row(2, lat(q[3]))])
    return np.linalg.solve(A, np.array([v, 0., 0., 0.]))


def integrate(q0, v_of_t, steer_of_t, T, L1, h, L2, dt=1 / 240):
    """Midpoint rule. Returns times and (N, 4) x, z, yaw1, yaw2 (continuous)."""
    n = round(T / dt)
    q, out = np.array(q0, float), [np.array(q0, float)]
    for i in range(n):
        t = i * dt
        k = qdot(q, v_of_t(t), steer_of_t(t), L1, h, L2)
        q = q + dt * qdot(q + dt / 2 * k, v_of_t(t + dt / 2), steer_of_t(t + dt / 2), L1, h, L2)
        out.append(q)
    return np.arange(n + 1) * dt, np.array(out)


def ackermann(d, L1, track):
    """(left, right) wheel angles for bicycle angle d (left positive)."""
    t = math.tan(d)
    return math.atan(t / (1 - t * track / (2 * L1))), math.atan(t / (1 + t * track / (2 * L1)))


def write_log(path, L1=5.8, h=0.4, L2=12.0, max_steer=0.6, T=40., seed=0, noise=0.0, track=2.0):
    """Reverse, stop, forward, 60 Hz, with a pause, body origins away from the axles."""
    rng = np.random.default_rng(seed)
    a, b, c = rng.uniform(.15, .5), rng.uniform(.3, .6), rng.uniform(0, 6)
    def v_of(t): return -1.0 + .2 * math.sin(.4 * t + c) * min(1, max(0, T * .5 - t)) if t < T * .5 else min(1.2, -1.0 + (t - T * .5) * .5)
    def cmd(t): return a * math.sin(b * t + c) + .1 * math.sin(1.3 * t)
    def steer(t): return max_steer * cmd(t)
    y = rng.uniform(-3, 3)
    ts, q = integrate([100., -50., y, y + rng.uniform(-.2, .2)], v_of, steer, T, L1, h, L2)
    rz, tz = 2.5, 5.0                    # axle behind body origin, as in SCS local coordinates
    hook1, hook2 = rz - h, tz - L2
    def w(n, x, zpos, s): return {f"wheel.position[{n}]": [x, 0, zpos], f"wheel.steerable[{n}]": s,
                                  f"wheel.simulated[{n}]": True}
    truck = {"hook.position": [0, 0, hook1], **w(0, -track / 2, rz - L1, True), **w(1, track / 2, rz - L1, True),
             **w(2, -1, rz, False), **w(3, 1, rz, False)}
    trailer = {"hook.position": [0, 0, hook2], **w(0, -1, tz, False), **w(1, 1, tz, False)}
    rows, seq = [], 0
    for i in range(0, len(ts), 4):
        t, (x, z, y1, y2) = ts[i], q[i]
        v, d = v_of(t), steer(t)
        dl, dr = ackermann(d, L1, track)
        o1 = np.array([x, z]) + rz * _f(y1)
        o2 = _points(q[i], L1, h, L2)[2] + tz * _f(y2)
        n = noise * rng.standard_normal(6)
        ch = {"truck.world.placement": [o1[0] + n[0], 0., o1[1] + n[1], y1 + n[2] * .1, 0., 0.],
              "trailer.world.placement": [o2[0] + n[3], 0., o2[1] + n[4], y2 + n[5] * .1, 0., 0.],
              "truck.local.velocity.linear": [0., 0., -v], "truck.speed": v, "trailer.connected": True,
              "truck.wheel.steering": [dl, dr, 0., 0.], "truck.input.steering": cmd(t),
              "truck.effective.steering": cmd(t)}
        # a 3 s pause: wall clock runs on, sim clock does not
        wall = t + (3. if t > 15 else 0.)
        msg = {"t": "frame", "seq": seq, "wall_us": int(wall * 1e6), "sim_us": int(t * 1e6), "paused": False,
               "recv_us": int(wall * 1e6) + 300, "ch": ch}
        rows.append(flatten(msg))
        seq += 1
        if i // 4 == (15 * 60):
            for _ in range(5):
                rows.append(flatten({**msg, "paused": True, "seq": seq}))
                seq += 1
    write(path, rows, {"t": "hello", "game_name": "synthetic"}, {"truck": truck, "trailer.0": trailer}, [])
