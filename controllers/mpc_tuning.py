"""MPC tuning procedure (Phase 4): same budget, seed, tuning set and cost as the PID (Phase 3).

Candidate 0 = the hand-chosen defaults in controllers/mpc.py; then N_GLOBAL Latin-hypercube candidates over
the space below; then N_LOCAL candidates around the best so far. Objective: shared cost (analysis/cost.py)
summed over sim.scenarios.tuning_set(), averaged over the nominal plant and the seeded perturbed plants of
sim/uncertainty.py (decision D8), sensor-noise seed 0, persistence forecast.
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.stats import qmc

from analysis.cost import episode_cost
from analysis.metrics import compute
from sim import scenarios as S
from sim.run_sim import simulate

SEED = 2026
N_GLOBAL, N_LOCAL = 48, 15            # + candidate 0 = 64 closed-loop evaluations (same as PID)

SEARCH_SPACE = {
    "margin": "1 to 6 K below the 85 C limit",
    "w_slack": "1 to 50 x the shared overshoot price (log-uniform)",
    "w_move": "1e-4 to 1e-1 quadratic move penalty (log-uniform)",
    "obs_gain": "0.2 to 0.9 observer correction per second",
    "k_heat": "0.05 to 2 kW per K per s heat-bias integrator (log-uniform)",
    "k_fw": "0.005 to 0.2 facility-water bias integrator (log-uniform)",
    "Np": "8 to 20 decisions (40 to 100 s horizon)",
}


def candidate_from(x: np.ndarray) -> dict:
    lg = lambda u, lo, hi: float(np.exp(np.log(lo) + u * (np.log(hi) - np.log(lo))))  # noqa: E731
    lin = lambda u, lo, hi: float(lo + u * (hi - lo))                                 # noqa: E731
    return dict(margin=lin(x[0], 1.0, 6.0), w_slack=lg(x[1], 1.0, 50.0), w_move=lg(x[2], 1e-4, 1e-1),
                obs_gain=lin(x[3], 0.2, 0.9), k_heat=lg(x[4], 0.05, 2.0), k_fw=lg(x[5], 0.005, 0.2),
                Np=int(round(lin(x[6], 8, 20))), Nc=3, Ts=5)


def evaluate(cfg: dict) -> dict:
    """Robust objective (decision D8), identical to the PID's: shared cost summed over the tuning scenarios,
    averaged over the nominal plant and the seeded perturbed tuning plants."""
    from controllers.mpc import MPC
    from sim.uncertainty import tuning_plants

    per_plant = []
    for ov in tuning_plants():
        per = {}
        for sc in S.tuning_set():
            c = MPC(cfg)
            m = compute(simulate(c, sc, seed=0, plant_overrides=ov))
            per[sc.name] = dict(J=episode_cost(m), peak_T=m["peak_T"], Ks_above=m["Ks_above"],
                                failures=c.failures, solve_ms_p95=float(np.percentile(c.solve_times, 95) * 1e3))
        per_plant.append(per)
    J = float(np.mean([sum(v["J"] for v in per.values()) for per in per_plant]))
    return dict(J=J, per_scenario=per_plant[0], per_plant=per_plant)


def _eval(cfg):
    return cfg, evaluate(cfg)


def search(defaults: dict, workers: int | None = None) -> dict:
    rng = np.random.default_rng(SEED)
    workers = workers or min(8, os.cpu_count() or 1)
    X = list(qmc.LatinHypercube(d=7, seed=rng).random(N_GLOBAL))
    cfgs = [dict(defaults)] + [candidate_from(x) for x in X]
    with ProcessPoolExecutor(workers) as ex:
        results = list(ex.map(_eval, cfgs))
    best = int(np.argmin([r[1]["J"] for r in results]))
    xb = X[best - 1] if best > 0 else np.array([0.4, 0.41, 0.33, 0.43, 0.67, 0.68, 0.33])   # defaults, mapped
    local = [candidate_from(np.clip(xb + rng.normal(0, 0.08, 7), 0, 1)) for _ in range(N_LOCAL)]
    with ProcessPoolExecutor(workers) as ex:
        results += list(ex.map(_eval, local))
    best = int(np.argmin([r[1]["J"] for r in results]))
    return dict(best_index=best, best_cfg=results[best][0], best_eval=results[best][1],
                default_eval=results[0][1],
                history=[dict(index=i, stage="default" if i == 0 else ("global" if i <= N_GLOBAL else "local"),
                              J=r[1]["J"]) for i, r in enumerate(results)])
