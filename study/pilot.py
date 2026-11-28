"""One-person pilot: unassisted pre-test -> coached block -> unassisted post-test, one session manifest.

    uv run python -m study.pilot --participant P001 --scenario scenarios/<bay or virtual>.yaml --yard-confirmed
    uv run python -m study.pilot --participant P001 --scenario <yaml> --sim                 dry run (fake ATS)
    uv run python -m rl.learner.fit data/sessions/P001/pilot_<stamp>/manifest.json            fit afterwards

Each block is one call of deploy.coach (its public main(); never edited here). Default (real runs): --human keys
--direction keys --keys left,right,up,down: the learner steers with left/right AND chooses the direction with the
lever keys (hold up = creep forward / pull-up, hold down = creep in reverse, neither = brake and hold); the
autopilot only holds the creep speed, shifts at a standstill and does rescues and drive-backs. --direction auto
lets the scripted HumanSpeed rule pick the direction instead. --sim: the simulated learner (--sim-theta) and
--direction auto unless --direction keys is given (then the real keyboard is read, nothing is sent to ATS). pre / post: lam = 0 (pure human steering; the expert is still computed and logged as
cmd.expert). coached: --coach rbf (default; fades 0.8 -> 0 over the block), mia, a learned coach .ts from
rl.export, or a number for a constant lam. Arguments this runner does not know are passed to every deploy.coach
call unchanged (e.g. --rules recover --reset drive --theta-estimate 0.4, or newer deploy.coach options).

Writes data/sessions/<participant>/pilot_<stamp>/manifest.json (participant CODE only, never a name), with
<block>/coach_<stamp>/attempt_NNN.{parquet,json} under it. The manifest is rewritten after every block, so an
interrupted session keeps what was done; --resume DIR continues it (finished blocks are skipped).
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

from ats_bridge.scorer import ScoringError, load_scenario

from . import consent
from .session import participant_id, write_json

ROOT = Path(__file__).resolve().parents[1]
BLOCKS = ("pre", "coached", "post")
OWN = {"--scenario", "--expert", "--attempts", "--out", "--human", "--lam", "--coach", "--theta", "--sim",
       "--seed", "--yard-confirmed", "--direction", "--keys"}  # deploy.coach options this runner sets itself


def coach_args(coach):
    """--coach value -> deploy.coach arguments."""
    try:
        return ["--lam", str(float(coach))]
    except ValueError:
        return ["--coach", str(coach)]


def block_argv(a, block, n, out_dir, extra, index):
    argv = ["--scenario", str(a.scenario), "--expert", str(a.expert), "--attempts", str(n), "--out", str(out_dir),
            "--yard-confirmed"]
    if a.sim:
        argv += ["--sim", "--seed", str(a.seed + index)]
    argv += ["--human", a.human, "--direction", a.direction, "--keys", a.keys]
    if a.human == "sim":
        argv += ["--theta", str(sim_theta(a.sim_theta, index))]
    argv += coach_args(a.coach) if block == "coached" else ["--lam", "0"]
    return argv + list(extra)


def sim_theta(spec, index):
    vals = [float(v) for v in str(spec).split(",")]
    return vals[min(index, len(vals) - 1)]


def _rel(p, base):
    try:
        return str(Path(p).resolve().relative_to(base.resolve()))
    except ValueError:
        return str(Path(p).resolve())


def collect_block(block_dir, block, session_dir, offset):
    """Attempt entries from the newest deploy.coach output dir in block_dir."""
    runs = sorted(Path(block_dir).glob("coach_*"))
    if not runs:
        return None, []
    run = runs[-1]
    summ = json.loads((run / "summary.json").read_text()) if (run / "summary.json").exists() else {}
    out = []
    for i, r in enumerate(summ.get("results", []), 1):
        base = run / f"attempt_{i:03d}"
        sc = r.get("score") or {}
        fin = r.get("final") or {}
        start = base.with_name(base.name + "_start.parquet")
        out.append({"block": block, "attempt": i, "index": offset + i,
                    "parquet": _rel(base.with_suffix(".parquet"), session_dir) if base.with_suffix(".parquet").exists()
                    else None,
                    "json": _rel(base.with_suffix(".json"), session_dir) if base.with_suffix(".json").exists() else None,
                    "start_parquet": _rel(start, session_dir) if start.exists() else None,
                    "outcome": r.get("outcome"), "time_s": r.get("time_s"), "pull_ups": r.get("pull_ups"),
                    "encroachments": r.get("encroachments"), "jackknifes": r.get("jackknifes"),
                    "rescues": r.get("rescues"), "score": sc.get("total"), "penalty_points": sc.get("penalties"),
                    "final_lateral_m": fin.get("lateral_m"), "final_heading_rad": fin.get("heading_rad"),
                    "abort": r.get("abort")})
    return run, out


def rig_ids(session_dir, attempts):
    from ats_bridge.recorder import load
    for a in attempts:
        if a.get("parquet"):
            c = load(session_dir / a["parquet"])[1]["configs"]
            return {"truck": (c.get("truck") or {}).get("id"), "trailer": (c.get("trailer.0") or {}).get("id")}
    return None


def summarize(attempts):
    def mean(v):
        v = [x for x in v if x is not None]
        return sum(v) / len(v) if v else None
    out = {}
    for b in BLOCKS:
        sel = [a for a in attempts if a["block"] == b]
        if not sel:
            continue
        out[b] = {"n": len(sel), "success_rate": mean([a["outcome"] == "success" for a in sel]),
                  **{f"{k}_mean": mean([a[k] for a in sel]) for k in
                     ("time_s", "pull_ups", "encroachments", "rescues", "score")},
                  "final_lateral_abs_mean_m": mean([abs(a["final_lateral_m"]) for a in sel
                                                    if a["final_lateral_m"] is not None])}
    if "pre" in out and "post" in out:
        out["post_minus_pre"] = {k: (out["post"][k] - out["pre"][k]) for k in out["pre"]
                                 if k != "n" and out["pre"][k] is not None and out["post"][k] is not None}
    return out


def main(argv=None, show=print, ask=input, run_block=None):
    ap = argparse.ArgumentParser(prog="python -m study.pilot", description=__doc__.split("\n")[0])
    ap.add_argument("--participant", type=participant_id, required=True, help="pseudonymous code, e.g. P001")
    ap.add_argument("--scenario", type=Path, required=True, help="anchored spec (deploy.bay or deploy.virtual)")
    ap.add_argument("--expert", default=str(ROOT / "data/models/deploy/expert.ts"))
    ap.add_argument("--pre", type=int, default=2, help="unassisted pre-test attempts")
    ap.add_argument("--coached", type=int, default=15)
    ap.add_argument("--post", type=int, default=2)
    ap.add_argument("--coach", default="rbf", help="rbf, mia, a coach .ts, or a constant lam such as 0.5")
    ap.add_argument("--human", choices=("keys", "sim"), help="steering source (default: keys; sim with --sim)")
    ap.add_argument("--direction", choices=("keys", "auto"),
                    help="who picks forward/reverse/stop: keys = the learner's up/down (default), auto = scripted "
                         "(default with --sim)")
    ap.add_argument("--keys", default="left,right,up,down", help="left,right,forward,reverse keys")
    ap.add_argument("--blocks", default=",".join(BLOCKS), help="subset to run, e.g. post")
    ap.add_argument("--sim", action="store_true", help="dry run against deploy.fake_ats with the sim learner")
    ap.add_argument("--sim-theta", default="0.3,0.5,0.6", help="sim learner skill per block (pre,coached,post)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--yard-confirmed", action="store_true")
    ap.add_argument("--consent-file", type=Path)
    ap.add_argument("--no-consent", action="store_true", help="self-pilot by the researcher: skip the consent screen")
    ap.add_argument("--out", type=Path, default=ROOT / "data/sessions")
    ap.add_argument("--resume", type=Path, help="session directory to continue")
    a, extra = ap.parse_known_args(argv)
    a.human = a.human or ("sim" if a.sim else "keys")
    a.direction = a.direction or ("auto" if a.sim else "keys")
    clash = sorted({x.split("=")[0] for x in extra} & OWN)
    if clash:
        ap.error(f"{clash} are set by the pilot runner; use its own options")
    if not a.sim and not a.yard_confirmed:
        ap.error("refusing to move the truck: confirm the yard is clear with --yard-confirmed")
    try:
        spec = load_scenario(a.scenario)
    except (ScoringError, OSError) as e:
        ap.error(f"cannot load scenario: {e}")
    if not spec.get("world_origin") or None in spec["world_origin"].values():
        ap.error(f"{a.scenario} has no world_origin: capture a bay (deploy.bay) or anchor one (deploy.virtual)")
    wanted = [b for b in a.blocks.split(",") if b]
    if set(wanted) - set(BLOCKS):
        ap.error(f"blocks must be among {BLOCKS}")
    if run_block is None:
        from deploy import coach
        run_block = coach.main

    if a.resume:
        sdir = a.resume
        man = json.loads((sdir / "manifest.json").read_text())
        if man["participant"] != a.participant:
            ap.error("participant code differs from the resumed session")
    else:
        if a.sim or a.no_consent:
            agreed = {"skipped": "sim dry run" if a.sim else "self-pilot (--no-consent)"}
        else:
            agreed = consent.ask(a.consent_file, read=ask, show=show)
            if agreed is None:
                show("No consent given; nothing was recorded.")
                return 1
        sdir = a.out / a.participant / f"pilot_{time.strftime('%Y%m%d_%H%M%S')}"
        sdir.mkdir(parents=True, exist_ok=False)
        man = {"kind": "cdl_pilot_session", "version": 1, "participant": a.participant,
               "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "sim": a.sim, "consent": agreed,
               "scenario": {"path": str(Path(a.scenario).resolve()), "name": spec["name"],
                            "sha256": hashlib.sha256(Path(a.scenario).read_bytes()).hexdigest(),
                            "status": spec.get("status")},
               "rig": {"spec": spec["rig"], "ids": None}, "expert": str(a.expert), "coach": a.coach,
               "plan": {"pre": a.pre, "coached": a.coached, "post": a.post}, "passthrough": extra,
               "human": a.human, "direction": a.direction, "keys": a.keys,
               "blocks": [], "attempts": []}
        write_json(sdir / "manifest.json", man)
    show(f"session {sdir}")
    counts = {"pre": a.pre, "coached": a.coached, "post": a.post}
    code = 0
    for i, block in enumerate(BLOCKS):
        if block not in wanted or counts[block] <= 0:
            continue
        if any(b["block"] == block and b["status"] == "done" for b in man["blocks"]):
            show(f"block {block}: already done, skipped")
            continue
        what = "coached (" + a.coach + ")" if block == "coached" else "unassisted (lam 0)"
        if not a.sim:
            keys = a.keys.split(",")
            lever = (f"; hold {keys[2]} = forward, {keys[3]} = reverse, neither = stop" if a.direction == "keys"
                     and len(keys) == 4 else "; the autopilot picks the direction")
            reply = ask(f"\nBlock {block}: {counts[block]} attempts, {what}. Steer with {keys[0]}/{keys[1]}{lever}. "
                        "The autopilot does creep speed, shifts, rescues and drive-backs. Click into ATS after "
                        "pressing Enter. Enter = start, q = stop: ")
            if reply.strip().lower() == "q":
                show("stopped before block " + block)
                break
        bdir = sdir / block
        argv_b = block_argv(a, block, counts[block], bdir, extra, i)
        t0 = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        show(f"block {block}: deploy.coach {' '.join(argv_b)}")
        try:
            rc = run_block(argv_b, show=show)
        except SystemExit as e:  # deploy.dock.setup exits on refusals
            rc = e.code if isinstance(e.code, int) else 2
            show(f"block {block}: deploy.coach exited: {e.code}")
        offset = len([x for x in man["attempts"] if x["block"] != block])
        run, atts = collect_block(bdir, block, sdir, offset)
        man["attempts"] = [x for x in man["attempts"] if x["block"] != block] + atts
        man["blocks"] = [b for b in man["blocks"] if b["block"] != block] + [{
            "block": block, "status": "done" if rc == 0 and len(atts) == counts[block] else "incomplete",
            "code": rc, "attempts_planned": counts[block], "attempts_logged": len(atts),
            "lam": a.coach if block == "coached" else 0.0,
            "sim_theta": sim_theta(a.sim_theta, i) if a.human == "sim" else None, "human": a.human,
            "direction": a.direction, "argv": argv_b,
            "dir": _rel(run, sdir) if run else None, "started": t0, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}]
        if man["rig"]["ids"] is None:
            man["rig"]["ids"] = rig_ids(sdir, atts)
        man["summary"] = summarize(man["attempts"])
        write_json(sdir / "manifest.json", man)
        for x in atts:
            show(f"  {block} {x['attempt']}: {x['outcome']} {x['time_s'] or 0:.1f} s, {x['pull_ups']} pull-ups, "
                 f"score {x['score']}")
        if rc != 0:
            show(f"block {block} ended with code {rc}; resume with --resume {sdir}")
            code = rc
            break
    s = man.get("summary", {})
    if "post_minus_pre" in s:
        show("post - pre: " + ", ".join(f"{k} {v:+.2f}" for k, v in s["post_minus_pre"].items()))
    show(f"manifest: {sdir / 'manifest.json'}")
    show(f"fit the learner model: uv run python -m rl.learner.fit {sdir / 'manifest.json'}")
    return code


if __name__ == "__main__":
    sys.exit(main())
