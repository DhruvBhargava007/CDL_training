"""Coach benchmark: simulated pre-test -> coached block -> post-test over learner populations, all schemes at once.

    python -m rl.coach.benchmark --v4 data/models/v4/coach_v4.pt --v3 data/models/coach_v3.pt \
        --out data/results/coach_v4/main --seed 1

Protocol per learner (mirrors the planned study, CLAUDE.md Phase 9): n_test unassisted attempts from C0 (pre),
a coached block (block_s s or block_attempts attempts, whichever first; an unfinished attempt is cut), n_test
unassisted attempts (post). Skill is frozen during the tests (theta does not learn; guidance dependence D still
decays with unassisted segments, so the post-test starts at theta - delta D). Outcomes per attempt: success (C3
reached), time, pull-ups, CDL penalty points (score), final |lateral| and |heading| error (successful attempts),
rescues. "Improvement" = post minus pre per learner.

Every scheme drives the SAME learners (parameters, theta0) of each family: rows are laid out
[family][scheme][learner], so paired differences per learner cancel the learner variance. CIs are 95 % normal
intervals over learners (the simulation noise of each attempt is inside the per-learner variance).

Schemes: none (lam 0), expert (lam 1), rbf (fade lam0 -> lam1 over block progress), mia (minimal correction to
within tol of the expert, sees the learner command), mia_fade (MIA whose lam is scaled by (1 - progress)^k; a
hand-made hybrid we add as a stronger baseline), l2c_v3 (coach_v3.pt with the belief mean as theta), and coach v4
variants: l2c_v4 (deploy-faithful: belief from a prior N(0.3, 0.25) at the block start), l2c_v4_true (true
theta), l2c_v4_wrong (prior mean 0.9), l2c_v4_noisy (belief observations with extra noise, sd 0.5 on log gap and
log time), l2c_v4_const (constant theta 0.5, no belief: what deploy/coach.py does with --theta-estimate),
l2c_v4_pre (belief carried over from the pre-test; needs the study runner to pass it, see RESULTS.md).
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from rl.coach.baselines import mia_lambda, rbf_lambda
from rl.coach.env import to_lambda
from rl.coach.env_v4 import decode_lam
from rl.coach.features import FEATURE_KEYS
from rl.coach.session_v4 import PopSim
from rl.learner.population import FAMILIES, sample

MET = ("success", "time", "pullups", "points", "lat", "head", "rescues")
I_TH, I_SD = 25 + FEATURE_KEYS.index("theta_mean"), 25 + FEATURE_KEYS.index("theta_std")
I_WRONG = 25 + FEATURE_KEYS.index("wrong_ema")


def scheme_table(a, v3=None, v4=None, v4_extra=None):
    """name -> dict(fn(ctx, sim) -> lam, mu0, keep, noise, theta_mode)."""
    rbf = dict(zip(("lam0", "lam1", "power"), a.rbf))
    S = {
        "none": {"fn": lambda c, s: torch.zeros_like(c["e"])},
        "expert": {"fn": lambda c, s: torch.ones_like(c["e"])},
        "rbf": {"fn": lambda c, s: rbf_lambda(s.progress(), **rbf)},
        "mia": {"fn": lambda c, s: mia_lambda(c["h"], c["e"], a.mia_tol)},
        "mia_fade": {"fn": lambda c, s: mia_lambda(c["h"], c["e"], getattr(a, "fade_tol", 0.1))
                     * (1 - s.progress()) ** a.fade_k},
    }
    for tol in a.extra_mia:
        S[f"mia_{tol:g}"] = {"fn": lambda c, s, t=tol: mia_lambda(c["h"], c["e"], t)}
    for k in a.extra_fade:
        S[f"mia_fade_{k:g}"] = {"fn": lambda c, s, kk=k: mia_lambda(c["h"], c["e"], a.mia_tol) * (1 - s.progress()) ** kk}
    for r in a.extra_rbf:
        l0, l1 = (float(x) for x in r.split(":"))
        S[f"rbf_{l0:g}_{l1:g}"] = {"fn": lambda c, s, x=l0, y=l1: rbf_lambda(s.progress(), x, y, 1.0)}
    if v3 is not None:
        def f3(c, s):
            th = c["feats"][:, 0:1]
            return to_lambda(v3(torch.cat([c["obs"], th, c["e"][:, None], c["h"][:, None],
                                           (c["h"] - c["e"])[:, None]], -1))[:, 0])
        S["l2c_v3"] = {"fn": f3}
        S["l2c_v3_true"] = {"fn": f3, "theta_mode": "true"}
    if v4 is not None:
        f4 = lambda c, s: decode_lam(v4(c["coach_obs"]), c["h"], c["e"], v4.mode)
        S["l2c_v4"] = {"fn": f4}
        S["l2c_v4_true"] = {"fn": f4, "theta_mode": "true"}
        S["l2c_v4_wrong"] = {"fn": f4, "mu0": 0.9}
        S["l2c_v4_noisy"] = {"fn": f4, "noise": 0.5}
        S["l2c_v4_const"] = {"fn": f4, "theta_mode": "const"}
        S["l2c_v4_pre"] = {"fn": f4, "keep": True}
    for name, pol in (v4_extra or {}).items():  # checkpoint selection: belief-faithful variant only
        S[f"v4@{name}"] = {"fn": lambda c, s, p=pol: decode_lam(p(c["coach_obs"]), c["h"], c["e"], p.mode)}
    return S


def make_sim(a, B, expert_fn, belief_params, family="indist"):
    """--task v4: the fixed-start alley dock (rl.coach.session_v4); v5: the deployed task distribution (route from
    anywhere + varied slots with obstacles, rl.coach.session_v5) from episode library --lib."""
    if getattr(a, "task", "v4") == "v5":
        from rl.coach.session_v5 import PopSimV5
        return PopSimV5(B, expert_fn, family, a.device, a.seed, belief_params, a.block_s, a.block_attempts,
                        lib=a.lib, min_feasible=getattr(a, "min_feasible", 0.75))
    return PopSim(B, expert_fn, family, a.device, a.seed, belief_params, a.block_s, a.block_attempts)


@torch.no_grad()
def run(expert_fn, schemes, families, a, belief_params, log=print):
    """families: {name: n learners}. Returns per-row numpy results and layout."""
    names = list(schemes)
    S = len(names)
    layout, blocks = [], []
    for f, n in families.items():
        for si in range(S):
            layout.append((f, si, n))
    B = sum(n for _, _, n in layout)
    sim = make_sim(a, B, expert_fn, belief_params)
    dev = sim.device
    g = torch.Generator(dev).manual_seed(a.seed + 12345)
    fam_samples = {f: sample(FAMILIES[f], n, g, dev) for f, n in families.items()}
    for f, si, n in layout:
        blocks.append(fam_samples[f])
    pop = sim.pop
    pop.p = {k: torch.cat([b[k] for b in blocks]) for k in pop.p}
    pop.theta = pop.p["theta0"].clone()
    pop.D.zero_()
    sid = torch.cat([torch.full((n,), si, device=dev) for _, si, n in layout])
    all_ = torch.ones(B, dtype=torch.bool, device=dev)
    sim.new_attempt(all_)
    sim.base.set_theta(pop.theta_perf)

    def per_row(key, default):
        return torch.tensor([schemes[names[si]].get(key, default) for _, si, n in layout for _ in range(n)],
                            device=dev, dtype=torch.float32)

    mu0, keep = per_row("mu0", a.prior_mu), per_row("keep", False).bool()
    noise = per_row("noise", 0.0)
    sim.tracker.belief_noise = (noise, noise)
    tm = [schemes[names[si]].get("theta_mode", "") for _, si, n in layout for _ in range(n)]
    true_mode = torch.tensor([m == "true" for m in tm], device=dev)
    const_mode = torch.tensor([m == "const" for m in tm], device=dev)
    sim.tracker.reset_session(all_, mu0)

    nt = a.n_test
    phase = torch.zeros(B, dtype=torch.long, device=dev)
    tatt = torch.zeros(B, dtype=torch.long, device=dev)
    rec = torch.full((B, 2, nt, len(MET)), float("nan"), device=dev)
    z = torch.zeros(B, device=dev)
    acc = {k: torch.zeros(B, w, device=dev) for k, w in (("lam_th", 5), ("cnt_th", 5), ("lam_pr", 10),
                                                         ("cnt_pr", 10), ("lam_att", 16), ("cnt_att", 16))}
    sc = {k: z.clone() for k in ("lam_fwd", "n_fwd", "lam_wrong", "n_wrong", "lam_ok", "n_ok", "dlam", "jumps",
                                 "steps", "seg_pass", "seg_fail", "jack", "enc", "att", "lam_sum")}
    snap = {k: z.clone() for k in ("theta_pre", "theta_end", "perf_end", "D_end", "block_s")}
    snap["theta_pre"] = pop.theta.clone()
    trace = []
    lam_prev = z.clone()
    t0, step = time.time(), 0
    max_steps = int((getattr(a, "max_s", 0) or (2 * nt * 300 + a.block_s + 600)) / sim.dt)
    while step < max_steps:
        ctx = sim.observe()
        f = ctx["feats"]
        f[:, 0] = torch.where(true_mode, pop.theta, torch.where(const_mode, a.const_theta, f[:, 0]))
        f[:, 1] = torch.where(true_mode, 0.0, torch.where(const_mode, 0.25, f[:, 1]))
        ctx["coach_obs"] = torch.cat([ctx["obs"], f], -1)
        coached = phase == 1
        lam = z.clone()
        for si, nm in enumerate(names):
            lam = torch.where(sid == si, schemes[nm]["fn"](ctx, sim).clamp(0, 1), lam)
        lam = torch.where(coached, lam, 0.0)
        sim.learn = coached
        # coached-block behaviour statistics
        cf = coached.float()
        th_bin = (pop.theta * 5).long().clamp(max=4)
        pr_bin = (sim.progress() * 10).long().clamp(max=9)
        at_bin = sim.block_att.long().clamp(max=15)
        for key, b, w in (("th", th_bin, 5), ("pr", pr_bin, 10), ("att", at_bin, 16)):
            oh = torch.nn.functional.one_hot(b, w).float() * cf[:, None]
            acc[f"lam_{key}"] += oh * lam[:, None]
            acc[f"cnt_{key}"] += oh
        fwd = (sim.direction > 0).float() * cf
        wrong = (f[:, I_WRONG - 25] > 0.3).float() * cf * (1 - fwd)
        ok = cf * (1 - fwd) * (1 - wrong)
        sc["lam_fwd"] += fwd * lam
        sc["n_fwd"] += fwd
        sc["lam_wrong"] += wrong * lam
        sc["n_wrong"] += wrong
        sc["lam_ok"] += ok * lam
        sc["n_ok"] += ok
        d = (lam - lam_prev).abs() * cf * (sim.block_t > sim.dt * 1.5).float()
        sc["dlam"] += d
        sc["jumps"] += (d > 0.25).float()
        sc["steps"] += cf
        sc["lam_sum"] += cf * lam
        lam_prev = lam
        out = sim.apply(lam)
        info, done = out["info"], out["done"]
        sc["seg_pass"] += cf * out["success"].float()
        sc["seg_fail"] += cf * out["failure"].float()
        dc = done.float() * cf
        sc["jack"] += dc * info["jackknifes"].float()
        sc["enc"] += dc * info["encroachments"].float()
        sc["att"] += dc
        # unassisted tests
        test = (phase == 0) | (phase == 2)
        rd = done & test
        if bool(rd.any()):
            succ = info["success"].float()
            vals = torch.stack([succ, info["time"], info["pullups"].float(), info["score"],
                                torch.where(succ > 0, info["final_lateral"].abs(), float("nan")),
                                torch.where(succ > 0, info["final_heading"].abs(), float("nan")),
                                info["rescues"].float()], -1)
            idx = rd.nonzero()[:, 0]
            rec[idx, (phase[idx] == 2).long(), tatt[idx].clamp(max=nt - 1)] = vals[idx]
            tatt = tatt + rd.long()
        fin = test & (tatt >= nt)
        go = fin & (phase == 0)
        if bool(go.any()):
            saved = sim.tracker.belief.log_b.clone()
            sim.new_block(go, mu0)
            sim.tracker.belief.log_b = torch.where((go & keep)[:, None], saved, sim.tracker.belief.log_b)
            snap["theta_pre"] = torch.where(go, pop.theta, snap["theta_pre"])
            phase, tatt = torch.where(go, 1, phase), torch.where(go, 0, tatt)
        end = (phase == 1) & (sim.progress() >= 1)
        if bool(end.any()):
            snap["theta_end"] = torch.where(end, pop.theta, snap["theta_end"])
            snap["perf_end"] = torch.where(end, pop.theta_perf, snap["perf_end"])
            snap["D_end"] = torch.where(end, pop.D, snap["D_end"])
            snap["block_s"] = torch.where(end, sim.block_t, snap["block_s"])
            sim.new_attempt(end & ~done)
            phase, tatt = torch.where(end, 2, phase), torch.where(end, 0, tatt)
            sim.tracker.frozen = sim.tracker.frozen | end
        phase = torch.where(fin & (phase == 2), 3, phase)
        if step % 600 == 0:
            mu, _ = sim.tracker.belief.mean_std()
            trace.append(torch.stack([mu, pop.theta, coached.float()], -1).cpu())
        step += 1
        if step % 500 == 0:
            frac = (phase == 3).float().mean().item()
            log(f"  step {step} [{time.time() - t0:.0f}s] finished {frac:.3f} phases "
                f"{[(phase == k).float().mean().item() for k in range(4)]}")
            if frac == 1.0:
                break
    el = time.time() - t0
    log(f"run: {B} rows, {step} steps, {el:.0f}s, {B * step / el / 1e3:.0f}k learner-steps/s on {a.device}")
    res = {"rec": rec.cpu().numpy(), "acc": {k: v.cpu().numpy() for k, v in acc.items()},
           "sc": {k: v.cpu().numpy() for k, v in sc.items()}, "snap": {k: v.cpu().numpy() for k, v in snap.items()},
           "theta0": pop.p["theta0"].cpu().numpy(), "trace": torch.stack(trace).numpy(), "phase": phase.cpu().numpy(),
           "layout": layout, "names": names, "steps": step, "elapsed_s": el, "rows": B}
    return res


def _ci(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size < 2:
        return [float(x.mean()) if x.size else float("nan"), float("nan"), int(x.size)]
    return [float(x.mean()), float(1.96 * x.std(ddof=1) / math.sqrt(x.size)), int(x.size)]


def per_learner(res):
    """{family: {scheme: {metric: (n,) array}}} of per-learner outcomes."""
    rec, out, start = res["rec"], {}, 0
    for f, si, n in res["layout"]:
        sl = slice(start, start + n)
        start += n
        r = rec[sl]
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                pre, post = np.nanmean(r[:, 0], 1), np.nanmean(r[:, 1], 1)
        d = {}
        for j, m in enumerate(MET):
            d[f"pre_{m}"], d[f"post_{m}"], d[f"d_{m}"] = pre[:, j], post[:, j], post[:, j] - pre[:, j]
        sn = res["snap"]
        d["gain"] = sn["theta_end"][sl] - sn["theta_pre"][sl]
        d["retained_gain"] = sn["perf_end"][sl] - sn["theta_pre"][sl]
        d["D_end"] = sn["D_end"][sl]
        sc = res["sc"]
        for k in ("seg_pass", "seg_fail", "att", "steps"):
            d[k] = sc[k][sl]
        d["lam_mean"] = sc["lam_sum"][sl] / np.maximum(sc["steps"][sl], 1)
        d["theta0"] = res["theta0"][sl]
        d["jack_per_att"] = sc["jack"][sl] / np.maximum(sc["att"][sl], 1)
        d["enc_per_att"] = sc["enc"][sl] / np.maximum(sc["att"][sl], 1)
        d["_sl"] = sl
        out.setdefault(f, {})[res["names"][si]] = d
    return out


SUMMARY = ("d_success", "d_time", "d_pullups", "d_points", "d_lat", "d_head", "post_success", "pre_success",
           "gain", "retained_gain", "D_end", "lam_mean", "seg_pass", "seg_fail", "jack_per_att", "enc_per_att")


def summarize(res, ref=("none", "rbf", "mia", "mia_fade")):
    pl = per_learner(res)
    sc, acc = res["sc"], res["acc"]
    table = {}
    for f, schemes in pl.items():
        table[f] = {}
        for s, d in schemes.items():
            row = {k: _ci(d[k]) for k in SUMMARY}
            sl = d["_sl"]
            def ratio(a_, b_, sl=sl):
                return float(sc[a_][sl].sum() / max(sc[b_][sl].sum(), 1))
            row["lam_recovery_fwd"] = ratio("lam_fwd", "n_fwd")
            row["lam_wrongway"] = ratio("lam_wrong", "n_wrong")
            row["lam_normal"] = ratio("lam_ok", "n_ok")
            row["dlam_per_step"] = ratio("dlam", "steps")
            row["jumps_per_min"] = float(sc["jumps"][sl].sum() / max(sc["steps"][sl].sum(), 1) * 600)
            for key in ("th", "pr", "att"):
                c = acc[f"cnt_{key}"][sl].sum(0)
                row[f"lam_by_{key}"] = [float(v / ci) if ci > 0 else None
                                        for v, ci in zip(acc[f"lam_{key}"][sl].sum(0), c)]
            for r in ref:
                if r in schemes and r != s:
                    for k in ("d_success", "d_time", "d_pullups", "d_points", "retained_gain", "post_success"):
                        row[f"{k}_minus_{r}"] = _ci(d[k] - schemes[r][k])
            table[f][s] = row
    return table


def lam_by_attempt_tercile(res, scheme, family="indist"):
    """Mean lam per block attempt index for theta0 terciles (low < 0.2, mid 0.2-0.4, high >= 0.4)."""
    pl = per_learner(res)
    d = pl[family][scheme]
    sl, th = d["_sl"], d["theta0"]
    out = {}
    for name, m in (("low", th < 0.2), ("mid", (th >= 0.2) & (th < 0.4)), ("high", th >= 0.4)):
        s = res["acc"]["lam_att"][sl][m].sum(0)
        c = res["acc"]["cnt_att"][sl][m].sum(0)
        out[name] = [float(x / y) if y > 0 else None for x, y in zip(s, c)]
    return out


def plots(res, table, out, schemes_main):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(out)
    fams = list(table)
    # 1. improvements in-distribution
    f0 = "indist" if "indist" in table else fams[0]
    mets = [("d_success", "Δ success rate"), ("d_time", "Δ time (s)"), ("d_pullups", "Δ pull-ups"),
            ("d_points", "Δ penalty points"), ("retained_gain", "retained skill gain")]
    sch = [s for s in schemes_main if s in table[f0]]
    fig, axs = plt.subplots(1, len(mets), figsize=(4 * len(mets), 4), constrained_layout=True)
    for ax, (k, lab) in zip(axs, mets):
        m = [table[f0][s][k][0] for s in sch]
        e = [table[f0][s][k][1] for s in sch]
        cols = ["#c0392b" if s.startswith("l2c_v4") else "#7f8c8d" for s in sch]
        ax.barh(range(len(sch)), m, xerr=e, color=cols)
        ax.set_yticks(range(len(sch)), sch if ax is axs[0] else [""] * len(sch))
        ax.set_title(lab)
        ax.axvline(0, color="k", lw=0.5)
        ax.invert_yaxis()
    fig.suptitle(f"Post − pre (unassisted), family {f0}, 95% CI over learners")
    fig.savefig(out / "improvement_indist.png", dpi=120)
    plt.close(fig)
    # 2. paired L2C v4 - baselines by family
    for key in ("retained_gain", "d_success"):
        fig, ax = plt.subplots(figsize=(8, 0.5 + 0.45 * len(fams) * 3), constrained_layout=True)
        y, labels = 0, []
        for f in fams:
            if "l2c_v4" not in table[f]:
                continue
            for r, c in (("mia", "#2980b9"), ("rbf", "#27ae60"), ("mia_fade", "#8e44ad")):
                v = table[f]["l2c_v4"].get(f"{key}_minus_{r}")
                if v is None:
                    continue
                ax.errorbar(v[0], y, xerr=v[1], fmt="o", color=c)
                labels.append(f"{f}: v4 − {r}")
                y += 1
        ax.set_yticks(range(len(labels)), labels)
        ax.axvline(0, color="k", lw=0.5)
        ax.invert_yaxis()
        ax.set_title(f"Paired difference in {key} (L2C v4 with belief minus baseline), 95% CI")
        fig.savefig(out / f"paired_{key}.png", dpi=120)
        plt.close(fig)
    # 3. lam over attempts by skill tercile
    show = [s for s in ("l2c_v4", "mia", "rbf", "mia_fade") if s in table[f0]]
    fig, axs = plt.subplots(1, len(show), figsize=(4.5 * len(show), 3.6), constrained_layout=True, sharey=True)
    axs = np.atleast_1d(axs)
    for ax, s in zip(axs, show):
        t = lam_by_attempt_tercile(res, s, f0)
        for name, c in (("low", "#c0392b"), ("mid", "#e67e22"), ("high", "#27ae60")):
            v = [np.nan if x is None else x for x in t[name]]
            ax.plot(range(1, len(v) + 1), v, "o-", color=c, label=f"θ0 {name}")
        ax.set_title(s)
        ax.set_xlabel("attempt in coached block")
    axs[0].set_ylabel("mean λ")
    axs[0].legend()
    fig.savefig(out / "lambda_by_attempt.png", dpi=120)
    plt.close(fig)
    # 4. lam vs theta bin
    fig, ax = plt.subplots(figsize=(6, 4), constrained_layout=True)
    for s in show:
        v = [np.nan if x is None else x for x in table[f0][s]["lam_by_th"]]
        ax.plot([0.1, 0.3, 0.5, 0.7, 0.9], v, "o-", label=s)
    ax.set_xlabel("true skill θ")
    ax.set_ylabel("mean λ")
    ax.legend()
    fig.savefig(out / "lambda_by_theta.png", dpi=120)
    plt.close(fig)


def _v4_policy(path, device):
    from rl.coach.env_v4 import load_v4
    ac, meta = load_v4(path, device)

    def f(o):
        return ac.act(o)
    f.mode = meta.get("action", "lam")
    return f


def main(argv=None):
    from rl.export import load_expert_batched
    from rl.ppo import load_policy
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["v4", "v5"], default="v4", help="v5: route + varied slots (session_v5)")
    ap.add_argument("--lib", default="data/coach_v5/lib_eval.pt", help="--task v5 episode library")
    ap.add_argument("--min-feasible", type=float, default=0.75)
    ap.add_argument("--expert", help="default: expert.ts (v4) / expert_v3.ts (v5)")
    ap.add_argument("--belief", help="default: coach_v4_belief.json (v4) / coach_v5_belief.json (v5)")
    ap.add_argument("--v3")
    ap.add_argument("--v4")
    ap.add_argument("--v4-extra", nargs="*", default=[], help="name=path of more v4 checkpoints")
    ap.add_argument("--schemes", default="", help="comma list to keep (default all)")
    ap.add_argument("--families", default="indist:4096,lag:1024,bias:1024,sensitive:1024,fastslow:1024,"
                                          "paper:1024,skilled:1024")
    ap.add_argument("--n-test", type=int, default=2)
    ap.add_argument("--block-s", type=float, default=2400.0)
    ap.add_argument("--block-attempts", type=int, default=15)
    ap.add_argument("--rbf", type=float, nargs=3, default=(0.6, 0.0, 1.0), help="tuned on seed 900")
    ap.add_argument("--mia-tol", type=float, default=0.3, help="tuned on seed 900")
    ap.add_argument("--fade-k", type=float, default=1.0)
    ap.add_argument("--fade-tol", type=float, default=0.1, help="MIA tolerance inside mia_fade (tuned: 0.1)")
    ap.add_argument("--extra-mia", type=float, nargs="*", default=[])
    ap.add_argument("--extra-fade", type=float, nargs="*", default=[])
    ap.add_argument("--extra-rbf", nargs="*", default=[], help="lam0:lam1")
    ap.add_argument("--prior-mu", type=float, default=0.3)
    ap.add_argument("--const-theta", type=float, default=0.5)
    ap.add_argument("--max-s", type=float, default=0, help="cap on simulated seconds (tests)")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    torch.set_num_threads(16)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    v5 = a.task == "v5"
    a.expert = a.expert or ("data/models/deploy/expert_v3.ts" if v5 else "data/models/deploy/expert.ts")
    a.belief = a.belief or ("data/models/deploy/coach_v5_belief.json" if v5 else "data/models/deploy/coach_v4_belief.json")
    with open(a.belief) as f:
        bp = json.load(f)
    ef = load_expert_batched(a.expert, a.device)
    v3 = v4 = None
    if a.v3:
        ac3, _ = load_policy(a.v3, a.device)
        v3 = ac3.act
    if a.v4:
        v4 = _v4_policy(a.v4, a.device)
    extra = {}
    for item in a.v4_extra:
        nm, path = item.split("=")
        extra[nm] = _v4_policy(path, a.device)
    S = scheme_table(a, v3, v4, extra)
    if a.schemes:
        keep = a.schemes.split(",")
        S = {k: v for k, v in S.items() if k in keep or k.startswith("v4@")}
    fams = {f.split(":")[0]: int(f.split(":")[1]) for f in a.families.split(",")}
    logf = open(out / "log.txt", "a")  # noqa: SIM115

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()
    log(f"benchmark {vars(a)} schemes {list(S)} families {fams}")
    res = run(ef, S, fams, a, bp, log)
    table = summarize(res)
    with open(out / "summary.json", "w") as f:
        json.dump({"args": vars(a), "steps": res["steps"], "elapsed_s": res["elapsed_s"], "rows": res["rows"],
                   "device": a.device, "table": table,
                   "lam_by_attempt": {s: lam_by_attempt_tercile(res, s, next(iter(fams)))
                                      for s in S}}, f, indent=1)
    np.savez_compressed(out / "raw.npz", rec=res["rec"], theta0=res["theta0"], trace=res["trace"],
                        **{f"snap_{k}": v for k, v in res["snap"].items()})
    try:
        plots(res, table, out, list(S))
    except Exception as e:  # noqa: BLE001  plots are a convenience; the JSON is the result
        log(f"plot failed: {e!r}")
    for f, rows in table.items():
        log(f"== {f}")
        for s, r in rows.items():
            log(f"  {s:14s} dSucc {r['d_success'][0]:+.3f}±{r['d_success'][1]:.3f} "
                f"post {r['post_success'][0]:.3f} dTime {r['d_time'][0]:+.1f} dPull {r['d_pullups'][0]:+.2f} "
                f"dPts {r['d_points'][0]:+.2f} ret {r['retained_gain'][0]:.4f}±{r['retained_gain'][1]:.4f} "
                f"gain {r['gain'][0]:.4f} lam {r['lam_mean'][0]:.3f} D {r['D_end'][0]:.3f}"
                + "".join(f" | -{b}: ret {r[f'retained_gain_minus_{b}'][0]:+.4f}±{r[f'retained_gain_minus_{b}'][1]:.4f}"
                          f" succ {r[f'd_success_minus_{b}'][0]:+.3f}±{r[f'd_success_minus_{b}'][1]:.3f}"
                          for b in ("mia", "rbf", "mia_fade") if f"retained_gain_minus_{b}" in r))
    return table


if __name__ == "__main__":
    main()
