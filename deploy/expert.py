"""Run an exported expert on the anchored virtual alley dock in ATS (or --sim). Each attempt starts wherever the
truck is: the route tracker drives to the set-up pose (deploy.route_drive), then the expert steers alone;
lofisim's HumanSpeed rule chooses R / F / stop; the driver holds ~1 m/s and shifts at a standstill.

    python -m deploy.expert --scenario scenarios/alley_dock_v1_virtual_<stamp>.yaml --expert data/models/deploy/expert.ts \\
        --attempts 3 --yard-confirmed

--expert: an rl.export .ts file, a training .pt checkpoint, or "planner" (lofisim's geometric controller).
Writes data/deploy/expert_<stamp>/attempt_NNN.{parquet,json} and summary.json. Ctrl-C brakes and parks.
"""
import argparse
import json
import sys
import time

from .ats_driver import Abort
from .dock import DockRunner, ExpertSteer, add_args, load_expert, setup
from .route_drive import ROUTE_FILE


def main(argv=None, show=print, expert_fn=None):
    ap = argparse.ArgumentParser(prog="python -m deploy.expert", description=__doc__.split("\n")[0])
    add_args(ap)
    ap.add_argument("--expert", default="planner")
    a = ap.parse_args(argv)
    d, spec, world = setup(a, show)
    out = a.out / f"expert_{time.strftime('%Y%m%d_%H%M%S')}"
    policy = ExpertSteer(None)
    try:
        d.arm()
        runner = DockRunner(d, spec, policy, out, a.reset, a.attempts, a.max_steer, show,
                            slot_file=world.slot_file if world else None, rules=a.rules,
                            driveback=a.driveback, route_file=None if a.sim else ROUTE_FILE)
        policy.expert = expert_fn or load_expert(a.expert, runner.ctx)
        results = runner.run()
        code = 0
    except KeyboardInterrupt:
        d.emergency(Abort("Ctrl-C"))
        results, code = getattr(locals().get("runner"), "results", []), 1
    except Abort as e:
        d.emergency(e)
        results, code = getattr(locals().get("runner"), "results", []), 2
    finally:
        d.close()
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps({"scenario": spec["name"], "expert": a.expert, "results": results},
                                                 indent=2, default=str) + "\n")
    show(f"saved in {out}")
    return code


if __name__ == "__main__":
    sys.exit(main())
