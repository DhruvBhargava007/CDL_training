"""Fit learner and PFA to pilot data, and report checkpoint-level skill RMSE. Our procedure, not the paper's."""
import math

import torch

from rl.learner.model import LearnerParams, NoiseParams
from rl.learner.pfa import DEFAULT_RANGES, rates


def _logphi(x, mu, s):
    return -0.5 * ((x - mu) / s) ** 2 - s.log() - 0.5 * math.log(2 * math.pi)


def _emission(a, mu, s):
    """Censored Gaussian: clamped samples contribute tail mass."""
    cdf = torch.special.log_ndtr
    out = _logphi(a, mu, s)
    out = torch.where(a >= 1 - 1e-6, cdf((mu - 1) / s), out)
    return torch.where(a <= -1 + 1e-6, cdf((-1 - mu) / s), out)


def learner_nll(raw, expert, learner, theta, dt):
    """Mean NLL, sequences (N, T), theta (N,) constant per sequence. All samples must be one direction of travel.

    Two-mode (right/wrong-way) switching AR(1). The previous residual of a clamped sample is approximated by
    the clamped value, so heavy saturation biases tau_noise.
    """
    p = unpack(raw)
    rho, keep = torch.exp(-dt / p.tau_noise), torch.exp(-dt / p.tau_wrong)
    s = p.sigma(theta)
    pw = p.p_wrong(theta).clamp(1e-6, 1 - 1e-6)
    prior = torch.stack([1 - pw, pw], -1)  # (N, 2)
    tr = (keep * torch.eye(2) + (1 - keep) * prior[:, None, :]).log()  # (N, 2 from, 2 to)
    sign = torch.tensor([1.0, -1.0])
    mean = expert[..., None] * sign  # (N, T, 2)
    res = learner[..., None] - mean
    la = prior.log() + _emission(learner[:, 0, None], mean[:, 0], s[:, None])
    sc = s[:, None, None] * (1 - rho**2).sqrt()
    for t in range(1, learner.shape[1]):
        mu = mean[:, t, None, :] + rho * res[:, t - 1, :, None]  # (N, from, to)
        la = torch.logsumexp(la[:, :, None] + tr + _emission(learner[:, t, None, None], mu, sc), 1)
    return -torch.logsumexp(la, -1).mean() / learner.shape[1]


def unpack(raw):
    sp = torch.nn.functional.softplus
    return NoiseParams(sigma_novice=sp(raw[0]) + sp(raw[1]), sigma_expert=sp(raw[1]) + 1e-3,
                         tau_noise=sp(raw[2]) + 1e-2, wrong_novice=torch.sigmoid(raw[3]),
                         wrong_power=sp(raw[4]) + 0.1, tau_wrong=sp(raw[5]) + 1e-2)


def fit_learner(expert, learner, theta, dt, steps=250, lr=0.05):
    raw = torch.tensor([-0.5, -3.0, -0.5, -1.5, 1.0, 0.5], requires_grad=True)
    opt = torch.optim.Adam([raw], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        loss = learner_nll(raw, expert, learner, theta, dt)
        loss.backward()
        opt.step()
    with torch.no_grad():
        p = unpack(raw)
    return NoiseParams(**{k: float(v) for k, v in vars(p).items()}), float(loss.detach())


def direction_windows(expert, learner, direction, theta, length, sign):
    """Cut (N, T) logs into windows of `length` steps spent entirely in one direction (sign -1 or +1).
    Runs restart at every direction change, so the mode re-draw never falls inside a window."""
    es, ls, ths = [], [], []
    for i in range(direction.shape[0]):
        ok = (direction[i] == sign).tolist()
        t = 0
        while t + length <= len(ok):
            if all(ok[t:t + length]):
                es.append(expert[i, t:t + length])
                ls.append(learner[i, t:t + length])
                ths.append(theta[i])
                t += length
            else:
                t += 1
    if not es:
        raise ValueError(f"no windows of {length} steps with direction {sign}")
    return torch.stack(es), torch.stack(ls), torch.stack(ths)


def fit_learner_directional(expert, learner, direction, theta, dt, length=40, **kw):
    """Separate forward and reverse fits from mixed R/F logs."""
    fits = {k: fit_learner(*direction_windows(expert, learner, direction, theta, length, s), dt, **kw)[0]
            for k, s in (("rev", -1), ("fwd", 1))}
    return LearnerParams(**fits)


def _grid_transitions(grid, params):
    """(2, G, G): [failure, success] matrices for a uniform grid."""
    a, b, f = rates(grid, params.expand(len(grid), 6))
    g = len(grid)
    up, down = torch.arange(g).add(1).clamp(max=g - 1), torch.arange(g).sub(1).clamp(min=0)
    eye = torch.eye(g)
    s = eye[up] * a[:, None] + eye[down] * b[:, None] + eye * (1 - a - b)[:, None]
    return torch.stack([eye[up] * f[:, None] + eye * (1 - f)[:, None], s])


def filter_skill(params, sigma, obs, success, levels=11):
    """HMM filter. obs (N, K): noisy per-checkpoint skill readings. success (N, K) bool: outcome of segment k,
    which drives the transition from reading k to k + 1.
    Returns (mean log-likelihood, one-step-ahead predictions (N, K))."""
    grid = torch.linspace(0, 1, levels)
    tr = _grid_transitions(grid, params)
    b = torch.full((obs.shape[0], levels), 1.0 / levels)
    ll, preds = torch.zeros(()), []
    for k in range(obs.shape[1]):
        preds.append(b @ grid)
        joint = (b + 1e-30).log() + _logphi(obs[:, k, None], grid, sigma)
        z = torch.logsumexp(joint, 1)
        ll = ll + z.mean()
        b = torch.einsum("ng,ngh->nh", (joint - z[:, None]).exp(), tr[success[:, k].long()])
    return ll / obs.shape[1], torch.stack(preds, 1)


def fit_pfa(obs, success, steps=250, lr=0.05, levels=11):
    """Max marginal likelihood for shared PFA params and reading noise. Returns (params (6,), sigma)."""
    mid = DEFAULT_RANGES.mean(1)
    pos = torch.tensor([True, False, True, False, True, False])
    raw = torch.where(pos, mid.log(), mid).clone().requires_grad_(True)
    ls = torch.tensor(-2.0, requires_grad=True)
    opt = torch.optim.Adam([raw, ls], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        ll, _ = filter_skill(torch.where(pos, raw.exp(), raw), ls.exp(), obs, success, levels)
        # weak prior: bS and aF are poorly identified from short sequences
        loss = -ll + 1e-3 * ((raw - torch.where(pos, mid.log(), mid)) ** 2).sum()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return torch.where(pos, raw.exp(), raw).clone(), ls.exp().clone()


def checkpoint_rmse(params, sigma, obs, success, target=None, levels=11):
    """One-step-ahead RMSE per checkpoint 1..K-1, shape (K-1,), against target (default: the readings).
    Use held-out sequences."""
    with torch.no_grad():
        _, pred = filter_skill(params, sigma, obs, success, levels)
    err = pred - (obs if target is None else target)
    return (err[:, 1:] ** 2).mean(0).sqrt()


# ---- human logs (deploy.* / study.pilot) ---------------------------------------------------------------------
# uv run python -m rl.learner.fit <manifest.json | session dir | parquet dir | attempt_NNN.parquet> ... [--theta T]
#
# Per control step (10 Hz, deploy.dock.CONTROL_DT) of every attempt log, the expert observation is rebuilt from the
# logged telemetry exactly as deploy does it (deploy.dock.DockObs: world -> scenario frame via world_origin, scorer
# time and checkpoint progress, the logged cmd.want as the gear intent) and the expert is re-run on it. The human's
# steering is cmd.human (blend runners) or, in logs without it, truck.input.steering. Direction = the engaged gear
# (reverse -1, drive +1; neutral samples are left out). Noise sigma, correlation time and wrong-way fraction are fit
# per direction with fit_learner on windows spent in one direction; per-checkpoint segment success stats come from
# the scored attempts (attempt_NNN.json, or a rescore of the parquet).
#
# One person has one (unknown) skill per block, so with a single assumed theta only the EFFECTIVE values at that
# skill are identified (sigma(theta), p_wrong(theta)). noise_params maps them onto rl.learner.model.NoiseParams by
# keeping the model defaults' sigma_expert and wrong_power (ASSUMPTION) and solving for sigma_novice and
# wrong_novice at the assumed theta (--theta, default 0: the fitted values ARE the novice values). With
# --theta-by-block giving >= 2 distinct thetas, all NoiseParams fields are fit jointly instead.
FIT_CONTROL_DT = 0.1  # deploy.dock.CONTROL_DT
BLOCK_ORDER = ("pre", "coached", "post")
SEGMENTS = (("C0", "C1"), ("C1", "C2"), ("C2", "C3"))


def _game_t(row, first):
    for k in ("paused_sim_us", "wall_us"):
        if row.get(k) is not None and first.get(k) is not None:
            return (row[k] - first[k]) / 1e6
    return 0.0


def control_rows(rows, dt=FIT_CONTROL_DT):
    """Indices of the control steps among attempt rows. deploy tags the row whose state the expert saw with the new
    cmd.expert, so a change of cmd.expert marks a step; a step whose output repeated exactly (saturated) is filled in
    when a step is overdue. Logs without cmd.expert: a dt grid on game time."""
    out, last, prev, first = [], None, None, rows[0] if rows else {}
    has = any(r.get("cmd.expert") is not None for r in rows)
    for k, r in enumerate(rows):
        if r.get("paused") or r.get("phase") not in (None, "attempt"):
            prev = None
            continue
        t = _game_t(r, first)
        if not has:
            if last is None or t - last >= dt - 1e-3:
                out.append(k)
                last = t
            continue
        e = r.get("cmd.expert")
        if e is None:
            continue
        if prev is None or e != prev:
            out.append(k)
            last = t
        elif t - last >= dt * 1.08:  # a step whose output repeated exactly: one frame late at most
            out.append(k)
            last += dt
        prev = e
    return out


def replay_attempt(path, spec, expert="data/models/deploy/expert.ts", dt=FIT_CONTROL_DT):
    """Rebuild expert observations from one attempt log and re-run the expert. Returns dict of numpy arrays:
    t, expert (replayed), logged_expert (nan if absent), human, direction (-1/0/+1), segment, next_cp, lam."""
    import numpy as np

    from ats_bridge.recorder import load
    from ats_bridge.scorer import Rig, Scorer
    from deploy.ats_driver import truck_state
    from deploy.dock import DockObs, load_expert

    table, meta = load(path)
    rows = table.to_pylist()
    configs = meta["configs"]
    rules = (meta.get("attempt") or {}).get("rules") or "recover"
    ctx = DockObs(spec, configs)
    f = expert if callable(expert) else load_expert(str(expert), ctx)
    scorer = Scorer(spec, Rig.build(spec, configs), "world", rules)
    ctrl = set(control_rows(rows, dt))
    first = rows[0] if rows else {}
    cols = {k: [] for k in ("t", "expert", "logged_expert", "human", "direction", "segment", "next_cp", "lam")}
    seg = None
    nan = float("nan")
    for k, r in enumerate(rows):
        if seg is not None and r.get("segment") != seg and scorer.status == "failed":
            scorer.resume()
            ctx.reset(False)
            if ctx.mode != "legacy":  # as deploy.dock: the expert drives on from the drive-back pose
                ctx.handoff(scorer.t, keep_time=True)
        seg = r.get("segment")
        rt = r.get("cmd.route")  # dock from anywhere (deploy.dock): route phase, then the handoff to the expert
        if rt is not None and scorer.status == "running":
            if rt and ctx.mode == "legacy":
                ctx.route()
            elif not rt and ctx.mode != "dock":
                ctx.handoff(scorer.t)
        if k in ctrl and scorer.status == "running":
            st = truck_state(r, configs)
            human = r.get("cmd.human", r.get("truck.input.steering"))
            if st is not None and st.hitch is not None and human is not None:
                ctx.update(st, scorer)
                w = r.get("cmd.want")
                if w is None:
                    ctx.want()
                else:
                    ctx.env.want = torch.tensor([int(w)])
                obs = ctx.obs()
                cols["t"].append(_game_t(r, first))
                cols["expert"].append(float(f(obs)))
                le = r.get("cmd.expert")
                cols["logged_expert"].append(nan if le is None else float(le))
                cols["human"].append(float(human))
                cols["direction"].append(int(st.gear))
                cols["segment"].append(int(seg or 0))
                cols["next_cp"].append(int(ctx.env.next_cp[0]))
                lam = r.get("cmd.lam_eff", r.get("cmd.lam"))
                cols["lam"].append(nan if lam is None else float(lam))
        scorer.feed(r)
    return {k: np.asarray(v, dtype=float) for k, v in cols.items()}


def runs(rep, dt=FIT_CONTROL_DT, gap=1.6):
    """Split a replay into contiguous runs (no time gap above gap * dt, same segment)."""
    import numpy as np
    t, s = rep["t"], rep["segment"]
    if len(t) == 0:
        return []
    cut = np.flatnonzero((np.diff(t) > gap * dt) | (np.diff(s) != 0)) + 1
    return [{k: v[a:b] for k, v in rep.items()} for a, b in zip(np.r_[0, cut], np.r_[cut, len(t)])]


def windows_from_runs(run_list, sign, length, thetas):
    """Concatenate direction_windows over runs. thetas: one assumed theta per run."""
    es, ls, ths = [], [], []
    for r, th in zip(run_list, thetas):
        if len(r["t"]) < length:
            continue
        try:
            e, a, w = direction_windows(torch.tensor(r["expert"], dtype=torch.float32)[None],
                                        torch.tensor(r["human"], dtype=torch.float32)[None],
                                        torch.tensor(r["direction"])[None], torch.tensor([float(th)]), length, sign)
        except ValueError:
            continue
        es.append(e)
        ls.append(a)
        ths.append(w)
    if not es:
        return None
    return torch.cat(es), torch.cat(ls), torch.cat(ths)


def descriptive(e, a):
    """Model-free numbers from (N, T) windows: residual std, lag-1 autocorrelation, sign disagreement."""
    r = a - e
    rc = r - r.mean(1, keepdim=True)
    ac = float((rc[:, 1:] * rc[:, :-1]).sum() / (rc ** 2).sum().clamp(min=1e-12))
    big = e.abs() > 0.2
    wrong = float(((a * e < 0) & big).sum() / big.sum().clamp(min=1)) if bool(big.any()) else float("nan")
    return {"residual_std": float(r.std()), "lag1_autocorr": ac, "sign_disagree_when_expert_gt_0.2": wrong}


def to_noise_params(eff, theta, default):
    """Effective (sigma, p_wrong at theta) + taus -> NoiseParams fields, keeping default sigma_expert/wrong_power."""
    th = min(max(float(theta), 0.0), 0.95)
    se, pw = default.sigma_expert, default.wrong_power
    sn = max((eff["sigma"] - se * th) / (1 - th), se)
    wn = min(eff["p_wrong"] / (1 - th) ** pw, 1.0)
    return {"sigma_novice": sn, "sigma_expert": se, "tau_noise": eff["tau_noise"], "wrong_novice": wn,
            "wrong_power": pw, "tau_wrong": eff["tau_wrong"]}


def fit_direction(run_list, thetas, sign, dt, length, steps, default):
    w = windows_from_runs(run_list, sign, length, thetas)
    if w is None:
        return {"n_windows": 0, "note": f"no {length}-step windows in this direction"}
    e, a, th = w
    p, nll = fit_learner(e, a, th, dt, steps=steps)
    distinct = sorted({round(float(v), 4) for v in th})
    th0 = distinct[0] if len(distinct) == 1 else None
    out = {"n_windows": int(e.shape[0]), "n_samples": int(e.numel()), "nll": nll, "descriptive": descriptive(e, a)}
    if th0 is not None:
        eff = {"sigma": float(p.sigma(torch.tensor(th0))), "p_wrong": float(p.p_wrong(torch.tensor(th0))),
               "tau_noise": p.tau_noise, "tau_wrong": p.tau_wrong}
        out |= {"assumed_theta": th0, "effective": eff, "noise_params": to_noise_params(eff, th0, default)}
    else:
        out |= {"assumed_theta": distinct, "noise_params": vars(p),
                "effective": {str(t): {"sigma": float(p.sigma(torch.tensor(t))),
                                       "p_wrong": float(p.p_wrong(torch.tensor(t)))} for t in distinct}}
    return out


def segment_stats(results):
    """results: [(block, attempt result dict)]. Per segment C0-C1, C1-C2, C2-C3: entered, reached, clean (reached
    without a rescue in it), rescues, pull-ups, passage time (s, attempt time between the checkpoints, so it includes
    the time before a rescue). Also per attempt rows for deploy.belief fitting."""
    import numpy as np
    rows = []
    for block, r in results:
        cps = {c["id"]: c["t"] for c in r.get("checkpoints", [])}
        resc = [e.get("to") for e in r.get("rescue_events", [])]
        pulls = [p.get("after") for p in r.get("penalties", []) if p.get("reason") == "pull_up"]
        for a, b in SEGMENTS:
            if a not in cps:
                continue
            reached = b in cps
            n_res = resc.count(a)
            rows.append({"block": block, "attempt": r.get("attempt"), "segment": f"{a}-{b}", "reached": reached,
                         "rescues": n_res, "clean": reached and n_res == 0, "pull_ups": pulls.count(a),
                         "time_s": (cps[b] - cps[a]) if reached else None})
    out = {}
    for a, b in SEGMENTS:
        name = f"{a}-{b}"
        for block in (None, *BLOCK_ORDER):
            sel = [x for x in rows if x["segment"] == name and (block is None or x["block"] == block)]
            if not sel:
                continue
            times = [x["time_s"] for x in sel if x["time_s"] is not None]
            tries = sum(1 + x["rescues"] for x in sel)
            d = {"entered": len(sel), "reached": sum(x["reached"] for x in sel),
                 "clean": sum(x["clean"] for x in sel), "rescues": sum(x["rescues"] for x in sel),
                 "tries": tries, "success_per_try": sum(x["reached"] for x in sel) / tries,
                 "reach_rate": sum(x["reached"] for x in sel) / len(sel),
                 "clean_rate": sum(x["clean"] for x in sel) / len(sel),
                 "pull_ups_mean": float(np.mean([x["pull_ups"] for x in sel])),
                 "time_mean_s": float(np.mean(times)) if times else None,
                 "time_sd_s": float(np.std(times, ddof=1)) if len(times) > 1 else None}
            out.setdefault(name, {})["all" if block is None else block] = d
    return out, rows


def collect(inputs):
    """Inputs -> list of attempt dicts {block, attempt, parquet, json, scenario_path}. A pilot manifest
    (study.pilot), a directory (its manifest.json if present, else every attempt_NNN.parquet below it) or files."""
    import json
    import re
    from pathlib import Path
    out = []
    for item in inputs:
        p = Path(item)
        man = p / "manifest.json" if p.is_dir() and (p / "manifest.json").exists() else p if p.suffix == ".json" else None
        if man is not None:
            m = json.loads(man.read_text())
            base = man.parent
            sc = m.get("scenario", {}).get("path")
            for a in m.get("attempts", []):
                if not a.get("parquet"):
                    continue
                out.append({"block": a.get("block"), "attempt": a.get("attempt"),
                            "parquet": str((base / a["parquet"]).resolve()),
                            "json": str((base / a["json"]).resolve()) if a.get("json") else None,
                            "scenario_path": sc})
            continue
        files = [p] if p.suffix == ".parquet" else sorted(p.rglob("attempt_*.parquet"))
        for f in files:
            if not re.fullmatch(r"attempt_\d+\.parquet", f.name):
                continue  # attempt_NNN_start.parquet is the drive-back
            js = f.with_suffix(".json")
            out.append({"block": None, "attempt": int(f.stem.split("_")[1]), "parquet": str(f),
                        "json": str(js) if js.exists() else None, "scenario_path": None})
    return out


def _spec_for(att, given, cache):
    from pathlib import Path

    from ats_bridge.recorder import load
    from ats_bridge.scorer import load_scenario
    root = Path(__file__).resolve().parents[2]
    path = given or att.get("scenario_path")
    if path is None:
        name = (load(att["parquet"])[1].get("attempt") or {}).get("scenario")
        path = root / "scenarios" / f"{name}.yaml"
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = root / path
    if str(path) not in cache:
        cache[str(path)] = load_scenario(path)
    return cache[str(path)]


def _result(att, spec):
    import json
    from pathlib import Path

    from ats_bridge.scorer import score_file
    if att.get("json") and Path(att["json"]).exists():
        r = json.loads(Path(att["json"]).read_text())
        r = r.get("result", r)  # study.session wraps it
    else:
        r = score_file(att["parquet"], spec)
    return {**r, "attempt": att.get("attempt")}


def fit_logs(inputs, scenario=None, expert="data/models/deploy/expert.ts", theta=0.0, theta_by_block=None,
             blocks=None, length=40, steps=250, per_block=True, show=print):
    """Full fit from human logs. Returns a JSON-able dict."""
    import math as m

    import numpy as np

    from rl.learner.model import LearnerParams
    atts = collect(inputs)
    if blocks:
        atts = [a for a in atts if a["block"] in blocks]
    if not atts:
        raise ValueError("no attempt logs found")
    cache, replays, results = {}, [], []
    for a in atts:
        spec = _spec_for(a, scenario, cache)
        rep = replay_attempt(a["parquet"], spec, expert)
        replays.append((a, rep))
        results.append((a["block"], _result(a, spec)))
        show(f"  {a['parquet']}: {len(rep['t'])} control steps")
    th_of = {**{b: theta for b in BLOCK_ORDER}, None: theta, **(theta_by_block or {})}
    dflt = LearnerParams()
    diffs = np.concatenate([np.abs(r["expert"] - r["logged_expert"]) for _, r in replays])
    diffs = diffs[np.isfinite(diffs)]
    out = {"kind": "learner_fit_from_logs", "dt": FIT_CONTROL_DT, "window_steps": length,
           "expert": str(expert), "assumed_theta": theta, "theta_by_block": theta_by_block,
           "n_attempts": len(atts), "n_control_steps": int(sum(len(r["t"]) for _, r in replays)),
           "expert_replay_vs_logged": {"n": int(diffs.size), "max_abs": float(diffs.max()) if diffs.size else None,
                                       "mean_abs": float(diffs.mean()) if diffs.size else None,
                                       "frac_gt_0.05": float((diffs > 0.05).mean()) if diffs.size else None},
           "noise_params_note": "rev/fwd.noise_params are rl.learner.model.NoiseParams fields; with one assumed theta "
                                "sigma_expert and wrong_power are the model defaults (not identified)"}

    def fit_set(pairs):
        rl, ths = [], []
        for a, r in pairs:
            for run in runs(r):
                rl.append(run)
                ths.append(th_of.get(a["block"], theta))
        return {k: fit_direction(rl, ths, s, FIT_CONTROL_DT, length, steps, getattr(dflt, k))
                for k, s in (("rev", -1), ("fwd", 1))}

    out |= fit_set(replays)
    if per_block:
        out["by_block"] = {}
        for b in BLOCK_ORDER:
            sel = [(a, r) for a, r in replays if a["block"] == b]
            if sel:
                out["by_block"][b] = fit_set(sel)
    out["segments"], out["segment_rows"] = segment_stats(results)
    out["attempts"] = [{"block": a["block"], "attempt": a["attempt"], "parquet": a["parquet"],
                        "outcome": r.get("outcome"), "time_s": r.get("time_s"), "pull_ups": r.get("pull_ups"),
                        "rescues": r.get("rescues"), "score": (r.get("score") or {}).get("total")}
                       for a, (_, r) in zip(atts, results)]

    def clean(x):
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        if isinstance(x, float) and not m.isfinite(x):
            return None
        return x
    return clean(out)


def _theta_map(s):
    out = {}
    for part in (s or "").split(","):
        if part.strip():
            k, _, v = part.partition("=")
            out[k.strip()] = float(v)
    return out or None


def main(argv=None, show=print):
    import argparse
    import json
    from pathlib import Path
    ap = argparse.ArgumentParser(prog="python -m rl.learner.fit",
                                 description="Fit the learner model (NoiseParams per direction) and segment stats "
                                             "to human logs.")
    ap.add_argument("inputs", nargs="+", help="pilot manifest.json, session/parquet directories or attempt parquets")
    ap.add_argument("--scenario", help="scenario YAML (default: the manifest's, else scenarios/<log scenario>.yaml)")
    ap.add_argument("--expert", default="data/models/deploy/expert.ts", help=".ts, .pt or planner")
    ap.add_argument("--theta", type=float, default=0.0, help="assumed skill of every block (default 0)")
    ap.add_argument("--theta-by-block", help="e.g. pre=0.2,coached=0.4,post=0.6 (>= 2 values: joint NoiseParams fit)")
    ap.add_argument("--blocks", help="comma list, e.g. pre,post (default all)")
    ap.add_argument("--window", type=int, default=40, help="window length in control steps (0.1 s)")
    ap.add_argument("--steps", type=int, default=250, help="Adam steps per fit")
    ap.add_argument("--no-per-block", action="store_true")
    ap.add_argument("--out", type=Path, help="JSON path (default: <manifest dir>/learner_fit.json or stdout only)")
    a = ap.parse_args(argv)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    res = fit_logs(a.inputs, a.scenario, a.expert, a.theta, _theta_map(a.theta_by_block),
                   a.blocks.split(",") if a.blocks else None, a.window, a.steps, not a.no_per_block, show)
    out = a.out
    if out is None:
        p = Path(a.inputs[0])
        if p.suffix == ".json":
            out = p.parent / "learner_fit.json"
        elif (p / "manifest.json").exists():
            out = p / "learner_fit.json"
    for k in ("rev", "fwd"):
        d = res[k]
        if d.get("effective") and "sigma" not in d["effective"]:
            show(f"{k}: {d['n_windows']} windows, joint NoiseParams {d['noise_params']}")
        elif d.get("effective"):
            e = d["effective"]
            show(f"{k}: {d['n_windows']} windows  sigma {e.get('sigma', float('nan')):.3f}  "
                 f"tau {e.get('tau_noise', float('nan')):.2f} s  wrong-way {e.get('p_wrong', float('nan')):.3f}  "
                 f"tau_wrong {e.get('tau_wrong', float('nan')):.2f} s")
        else:
            show(f"{k}: {d.get('note', d.get('noise_params'))}")
    for seg, d in res["segments"].items():
        x = d["all"]
        show(f"{seg}: entered {x['entered']}, reached {x['reached']}, clean {x['clean']}, rescues {x['rescues']}, "
             f"time {x['time_mean_s']}")
    if out is not None:
        Path(out).write_text(json.dumps(res, indent=1) + "\n")
        show(f"wrote {out}")
    return res


if __name__ == "__main__":
    main()
