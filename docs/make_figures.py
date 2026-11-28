"""Figures for docs/index.html, from logged data and trained models.

    uv run python docs/make_figures.py      (needs data/: ATS logs, calibration logs, models, coach runs)
"""
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "assets"
INK, MUTED, GRID = "#22303c", "#6b7a86", "#d9dee2"
TRACTOR, TRAILER, ACCENT, LAM = "#2f6fb0", "#7a8590", "#d4a017", "#c2452d"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "savefig.bbox": "tight",
                     "savefig.dpi": 160, "figure.facecolor": "white"})


def ats_run(run, name, title):
    from ats_bridge.livemap import draw_static
    from ats_bridge.recorder import load
    from ats_bridge.scorer import Rig, Scorer, load_scenario
    spec = load_scenario(ROOT / "scenarios/alley_dock_v1_vnl56_virtual_20261126_113924.yaml")
    table, meta = load(run)
    rig = Rig.build(spec, meta["configs"])
    sc = Scorer(spec, rig, frame="world", rules="recover")
    rows = table.to_pylist()
    bodies, trail, events = [], [], []
    for i, row in enumerate(rows):
        for e in sc.feed(row):
            if e["kind"] == "checkpoint":
                events.append((row["sim_us"] / 1e6, e["id"]))
        b = sc._bodies(row)
        if b is None:
            continue
        trail.append(b[1].point(0, b[1].rear))
        bodies.append((i, b))
    fig = plt.figure(figsize=(9.5, 4.2))
    ax = fig.add_axes([0.0, 0.0, 0.46, 1.0])
    draw_static(ax, spec)
    ax.grid(False)
    for _, (tr, tl) in bodies[:: max(1, len(bodies) // 14)] + [bodies[-1]]:
        for body, col in ((tr, TRACTOR), (tl, TRAILER)):
            c = np.array(body.corners())
            ax.fill(*c.T, fc="none", ec=col, lw=0.6, alpha=0.5)
    tr, tl = bodies[-1][1]
    for body, col in ((tr, TRACTOR), (tl, TRAILER)):
        c = np.array(body.corners())
        ax.fill(*c.T, fc=col, ec=col, lw=1, alpha=0.35)
    ax.plot(*np.array(trail).T, color=LAM, lw=1.2, label="trailer rear")
    ax.legend(loc="lower left", frameon=False, fontsize=8)
    t = np.array([r["sim_us"] for r in rows]) / 1e6
    t = t - t[0]
    hitch = np.degrees(np.unwrap(np.array([r["trailer.world.placement.yaw"] for r in rows])) -
                       np.unwrap(np.array([r["truck.world.placement.yaw"] for r in rows])))
    hitch = (hitch + 180) % 360 - 180
    ax2 = fig.add_axes([0.55, 0.56, 0.44, 0.38])
    ax2.plot(t, hitch, color=INK, lw=1)
    ax2.set_ylabel("hitch angle (deg)")
    ax2.axhspan(60, 90, color=LAM, alpha=0.08)
    ax2.axhspan(-90, -60, color=LAM, alpha=0.08)
    ax2.set_ylim(-75, 75)
    t0 = rows[0]["sim_us"] / 1e6
    for te, cid in events:
        ax2.axvline(te - t0, color=ACCENT, lw=0.8)
        ax2.text(te - t0, 70, cid, color=ACCENT, fontsize=7, ha="center", va="top")
    ax3 = fig.add_axes([0.55, 0.1, 0.44, 0.38], sharex=ax2)
    ax3.plot(t, [r["truck.speed"] for r in rows], color=TRACTOR, lw=1, label="speed (m/s)")
    ax3.plot(t, [r["truck.effective.steering"] for r in rows], color=MUTED, lw=1, label="effective steering")
    ax3.set_xlabel("game time (s)")
    ax3.legend(frameon=False, fontsize=7, loc="upper right")
    fig.suptitle(title, x=0.01, ha="left", fontsize=10, color=INK)
    fig.savefig(OUT / name)
    plt.close(fig)


def sim_render():
    from lofisim.render import render
    from rl.adapter import DockAdapter
    from rl.export import load_expert_batched
    env = DockAdapter(1, device="cpu", seed=3, reset_to="start", rules="recover", rigs=True)
    ef = load_expert_batched(ROOT / "data/models/deploy/expert.ts", "cpu")
    obs, states = env.reset(), []
    for _ in range(3000):
        states.append(env.env.state[0].clone())
        s = env.step(ef(obs).clamp(-1, 1)[:, None])
        obs = s.obs
        if bool(s.terminated[0] | s.truncated[0]):
            break
    render(env.env.sc, env.env.params, torch.stack(states), OUT / "sim_expert.png", every=max(1, len(states) // 16))
    return len(states)


def calibration_fig():
    from calibration.data import windows
    from calibration.fit import replay
    fit = json.loads((ROOT / "data/calibration/vnl56_dry53f_fit.json").read_text())
    th = np.array([fit["params"][k] for k in ("L1", "hitch_offset", "L2", "steer_gain", "steer_offset",
                                              "speed_gain")])
    logs = sorted((ROOT / "data/calibration/plugin_20261126_113425").glob("*.parquet"))
    w = windows(logs)
    p = replay(th, w)[0]
    d = w.data
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.6), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axs[0]
    for i in range(0, len(d["x"]), 2):
        ax.plot(d["x"][i], d["z"][i], color=GRID, lw=3, solid_capstyle="round")
        ax.plot(p[i, :, 0], p[i, :, 1], color=TRACTOR, lw=0.9)
    ax.plot([], [], color=GRID, lw=3, label="ATS (measured)")
    ax.plot([], [], color=TRACTOR, lw=0.9, label="lofisim, 5 s open-loop replay")
    ax.set_aspect("equal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("z (m)")
    ax.legend(frameon=False, fontsize=7, loc="best")
    ax.set_title("tractor rear axle, held-out drive", fontsize=9, loc="left")
    err = np.hypot(p[..., 0] - d["x"], p[..., 1] - d["z"])
    herr = np.degrees(np.abs(p[..., 3] - (d["tyaw"] - d["yaw"])))
    from calibration.data import DT
    tt = np.arange(err.shape[1]) * DT
    ax = axs[1]
    ax.plot(tt, np.sqrt((err ** 2).mean(0)) * 100, color=TRACTOR, lw=1.4, label="position RMSE (cm)")
    ax.plot(tt, np.sqrt((herr ** 2).mean(0)) * 10, color=LAM, lw=1.4, label="hitch RMSE (0.1 deg)")
    ax.set_xlabel("time into window (s)")
    ax.set_title(f"error growth over {len(d['x'])} windows", fontsize=9, loc="left")
    ax.legend(frameon=False, fontsize=7)
    fig.savefig(OUT / "calibration.png")
    plt.close(fig)


def sweep_fig():
    R = ROOT / "data/runs/coach_v2"
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.2), sharey=False)
    final = {}
    for f in sorted((R / "sweep_stopaware").glob("band_*.json")):
        final.update(json.loads(f.read_text())["results"])
    for ax, res, ttl in ((axs[0], json.loads((R / "sweep_paper.json").read_text()), "paper-style skill model"),
                         (axs[1], final, "guidance skill model (ours)")):
        bands = {}
        for k, v in res.items():
            band, lam = k.split("|")
            bands.setdefault(band, []).append((float(lam), v["gain"]))
        order = sorted(bands.items(), key=lambda kv: eval(kv[0])[0])
        for (band, pts), col in zip(order, (LAM, ACCENT, TRACTOR)):
            pts.sort()
            x, y = zip(*pts)
            lo, hi = eval(band)
            ax.plot(x, y, "o-", color=col, ms=3, lw=1.3, label=f"θ₀ {lo:.1f}–{hi:.1f}")
            j = int(np.argmax(y))
            ax.plot(x[j], y[j], "o", ms=7, mfc="none", mec=col)
        ax.set_xlabel("constant blend weight λ")
        ax.set_title(ttl, fontsize=9, loc="left")
    axs[0].set_ylabel("skill gain in 600 s")
    axs[1].legend(frameon=False, fontsize=7)
    fig.savefig(OUT / "sweep.png")
    plt.close(fig)


def eval_fig():
    F = ROOT / "data/runs/coach_v2/final_stopaware"
    rows = []
    for name, label in (("none", "no help"), ("rbf_tuned", "RBF fade (tuned)"), ("wmia", "MIA, state only"),
                        ("l2c_v2", "L2C v2"), ("mia", "MIA, sees input"), ("l2c_v3", "L2C v3")):
        p = F / f"{name}.json"
        if not p.exists():
            continue
        r = next(iter(json.loads(p.read_text())["results"].values()))
        rows.append((label, r["gain"][0], r["gain"][1], r.get("seg_lam_by_theta_bin") or r["lam_by_theta_bin"]))
    fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.4), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axs[0]
    y = np.arange(len(rows))
    pal = {"no help": "#9aa5ae", "RBF fade (tuned)": ACCENT, "MIA, state only": "#5c9e6e", "L2C v2": TRACTOR,
           "MIA, sees input": "#2e5e3e", "L2C v3": LAM}
    cols = [pal[r[0]] for r in rows]
    ax.barh(y, [r[1] for r in rows], xerr=[r[2] for r in rows], color=cols, height=0.6, error_kw={"lw": 0.8})
    ax.set_yticks(y, [r[0] for r in rows])
    lo = min(r[1] for r in rows) - 0.02
    ax.set_xlim(lo, max(r[1] for r in rows) + 0.015)
    ax.set_xlabel("mean skill gain, 40 min session (95% CI)")
    ax.grid(axis="y", visible=False)
    ax = axs[1]
    xb = (np.arange(5) + 0.5) / 5
    for (label, *_, lam), col in zip(rows, cols):
        if label == "no help":
            continue
        ax.plot(xb, lam, "o-", ms=3, lw=2 if col == LAM else 1.1, color=col, label=label, zorder=3 if col == LAM else 2)
    ax.set_xlabel("learner skill θ")
    ax.set_ylabel("mean λ per segment")
    ax.set_ylim(0, 0.8)
    ax.legend(frameon=False, fontsize=6.5, ncol=2)
    fig.savefig(OUT / "coach_eval.png")
    plt.close(fig)


def train_fig():
    path = ROOT / "data/runs/coach_v2/train_a.log"
    it, lams = [], {"0.0": [], "0.4": [], "0.8": []}
    for line in path.read_text().splitlines():
        m = re.match(r"\[\d+s\] (\d+) (\{.*\})", line)
        if not m:
            continue
        d = eval(m.group(2))
        it.append(int(m.group(1)))
        for k, v in lams.items():
            v.append(d.get(f"lam_{k}", np.nan))
    fig, ax = plt.subplots(figsize=(4.8, 2.8))
    for (k, v), col in zip(lams.items(), (LAM, ACCENT, TRACTOR)):
        ax.plot(it, v, color=col, lw=1.2, label=f"θ ≈ {k}+")
    ax.set_xlabel("PPO iteration")
    ax.set_ylabel("mean λ")
    ax.set_title("pure-PPO coach learns the trend", fontsize=9, loc="left")
    ax.legend(frameon=False, fontsize=7)
    fig.savefig(OUT / "coach_train.png")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (sweep_fig, eval_fig, train_fig, calibration_fig):
        try:
            f()
            print("ok", f.__name__)
        except Exception as e:  # noqa: BLE001 (keep going; report)
            print("FAILED", f.__name__, repr(e))
    try:
        print("ok sim_render", sim_render())
    except Exception as e:  # noqa: BLE001
        print("FAILED sim_render", repr(e))
    for run, name, title in (
            ("data/deploy/expert_20261126_113937/attempt_001.parquet", "ats_expert.png",
             "Expert policy docking in ATS (virtual dock, logged telemetry)"),
            ("data/deploy/coach_20261126_115521/attempt_001.parquet", "ats_coach.png",
             "Coached attempt in ATS: human arrow-key steering blended with the expert (λ = 0.8)")):
        try:
            ats_run(ROOT / run, name, title)
            print("ok", name)
        except Exception as e:  # noqa: BLE001
            print("FAILED", name, repr(e))
