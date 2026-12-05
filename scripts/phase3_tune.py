"""Phase 3: tune the PID on the TUNING scenarios and freeze it in configs/pid.json.

Run once: `make tune-pid` (takes a few minutes). Re-running reproduces the same file (fixed seed).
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
from controllers import pid_tuning as T  # noqa: E402


def main():
    t0 = time.time()
    fits = {loop: T.fit_fopdt(loop) for loop in T.BUMPS}
    base = {}
    for loop, f in fits.items():
        base[f"{loop}_Kc"], base[f"{loop}_Ti"] = T.simc(f)
    schedules = {"rack": T.static_gain_table(2, "T_gpu"), "prim": T.static_gain_table(1, "T_cdu_sup")}
    res = T.search(base, schedules)
    out = dict(
        frozen=dt.date.today().isoformat(),
        note="Tuned on sim.scenarios.tuning_set() only. Do not edit by hand; re-run scripts/phase3_tune.py.",
        controller=res["best_cfg"],
        schedules=schedules,
        provenance=dict(
            procedure="bump tests -> FOPDT fit -> SIMC (smooth) -> fixed-budget search on the tuning set",
            bump_fits=fits, simc_gains=base, search_space=T.SEARCH_SPACE, seed=T.SEED,
            budget=dict(simc=1, global_latin_hypercube=T.N_GLOBAL, local=T.N_LOCAL,
                        total=1 + T.N_GLOBAL + T.N_LOCAL),
            cost_weights=WEIGHTS,
            gain_spread_0p3_to_1=dict(rack=T.gain_spread(schedules["rack"]), prim=T.gain_spread(schedules["prim"])),
            simc_candidate=res["simc_eval"], best_index=res["best_index"], best=res["best_eval"],
            history=res["history"], runtime_s=round(time.time() - t0, 1),
        ),
    )
    path = ROOT / "configs" / "pid.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    print(f"best J = {res['best_eval']['J']:.4f} (candidate {res['best_index']}), "
          f"SIMC J = {res['simc_eval']['J']:.4f}, {out['provenance']['runtime_s']} s -> {path}")


if __name__ == "__main__":
    main()
