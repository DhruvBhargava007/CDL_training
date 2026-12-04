"""Markdown tables from rl.coach.benchmark summaries: python -m rl.coach.report_v4 data/results/coach_v4/main [...]"""
import json
import sys
from pathlib import Path


def fmt(v, d=3):
    return f"{v[0]:+.{d}f} ± {v[1]:.{d}f}"


def table(summary, family, schemes=None, refs=("mia", "mia_fade", "rbf", "none")):
    t = summary["table"][family]
    schemes = [s for s in (schemes or t) if s in t]
    head = ["scheme", "Δ success", "Δ time (s)", "Δ pull-ups", "Δ points", "retained skill gain", "mean λ", "D end"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for s in schemes:
        r = t[s]
        lines.append(f"| {s} | {fmt(r['d_success'])} | {fmt(r['d_time'], 1)} | {fmt(r['d_pullups'], 2)} | "
                     f"{fmt(r['d_points'], 1)} | {fmt(r['retained_gain'])} | {r['lam_mean'][0]:.3f} | "
                     f"{r['D_end'][0]:.3f} |")
    out = ["\n".join(lines)]
    for s in schemes:
        if not s.startswith("l2c_v4"):
            continue
        row = t[s]
        cells = [f"{s} − {b}: retained {fmt(row[f'retained_gain_minus_{b}'])}, Δsuccess "
                 f"{fmt(row[f'd_success_minus_{b}'])}, Δpoints {fmt(row[f'd_points_minus_{b}'], 1)}"
                 for b in refs if f"retained_gain_minus_{b}" in row]
        out.append("- " + "\n- ".join(cells))
    return "\n\n".join(out)


def ceiling(d):
    """Per family/scheme: fraction of learners at theta >= 0.99 at the block end, max possible gain (1 - theta0),
    gain and retained gain (from raw.npz + summary.json layout)."""
    import numpy as np
    s = json.loads((Path(d) / "summary.json").read_text())
    r = np.load(Path(d) / "raw.npz")
    fams = {f.split(":")[0]: int(f.split(":")[1]) for f in s["args"]["families"].split(",")}
    out, start = {}, 0
    for f, n in fams.items():
        for sch in s["table"][f]:
            sl = slice(start, start + n)
            start += n
            te, t0, tp = r["snap_theta_end"][sl], r["theta0"][sl], r["snap_perf_end"][sl]
            out.setdefault(f, {})[sch] = {"at_ceiling": float((te >= 0.99).mean()), "max_gain": float((1 - t0).mean()),
                                          "gain": float((te - t0).mean()), "retained": float((tp - t0).mean())}
    return out


def main(argv=None):
    for d in (argv or sys.argv[1:]):
        s = json.loads((Path(d) / "summary.json").read_text())
        for fam in s["table"]:
            print(f"\n### {d} — {fam}\n")
            print(table(s, fam))
        print(json.dumps(ceiling(d), indent=1))


if __name__ == "__main__":
    main()
