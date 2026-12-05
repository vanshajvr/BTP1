"""Phase 4: tune the MPC on the TUNING scenarios and freeze it in configs/mpc.json.

Same budget (64 evaluations), seed and tuning set as the PID. Takes about 20 minutes on 2 cores.
Never re-tune after looking at test results.
"""
from pathlib import Path
import datetime as dt
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.cost import WEIGHTS  # noqa: E402
from sim import uncertainty as U  # noqa: E402
from controllers import mpc_tuning as T  # noqa: E402
from controllers.mpc import DEFAULTS  # noqa: E402


def main():
    t0 = time.time()
    res = T.search(DEFAULTS)
    out = dict(
        frozen=dt.date.today().isoformat(),
        note="Tuned on sim.scenarios.tuning_set() only. Do not edit by hand; re-run scripts/phase4_tune.py.",
        controller=res["best_cfg"],
        provenance=dict(
            procedure="hand defaults -> fixed-budget search on the tuning set (same budget and seed as PID)",
            tuning_scenarios=[s.name for s in T.S.tuning_set()],
            robust_tuning=dict(decision="D8", perturbation=U.PERTURB, seed=U.TUNING_SEED,
                               plants=U.tuning_plants()), search_space=T.SEARCH_SPACE, seed=T.SEED,
            budget=dict(default=1, global_latin_hypercube=T.N_GLOBAL, local=T.N_LOCAL,
                        total=1 + T.N_GLOBAL + T.N_LOCAL),
            cost_weights=WEIGHTS, default_candidate=res["default_eval"], best_index=res["best_index"],
            best=res["best_eval"], history=res["history"], runtime_s=round(time.time() - t0, 1),
        ),
    )
    path = ROOT / "configs" / "mpc.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"mpc: best J = {res['best_eval']['J']:.4f} (candidate {res['best_index']}), "
          f"defaults J = {res['default_eval']['J']:.4f}, {out['provenance']['runtime_s']} s -> {path}")


if __name__ == "__main__":
    main()
