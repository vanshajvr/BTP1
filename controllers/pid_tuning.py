"""PID tuning procedure (Phase 3). Everything here uses the design plant and the TUNING scenarios only.

Stage 1  Bump tests: open-loop steps on the design plant at the nominal point (as a commissioning
         engineer would), first-order-plus-dead-time (FOPDT) fit per loop.
Stage 2  SIMC rules (Skogestad 2003, J. Process Control 13:291-309) give starting PI gains:
         tau_c = theta (tight but robust), Kc = tau / (|k| (tau_c + theta)), Ti = min(tau, 4 (tau_c + theta)).
Stage 3  Fixed-budget search on the tuning set, minimising the shared cost (analysis/cost.py) averaged over
         the nominal plant and the seeded perturbed plants of sim/uncertainty.py (decision D8, robust tuning):
         candidate 0 = SIMC gains with mid-range setpoints, then N_GLOBAL Latin-hypercube candidates over
         the space below, then N_LOCAL candidates around the best so far. The budget is fixed in advance
         so the PID gets a stated, reproducible tuning effort (the same idea applies to MPC weights).
"""
from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import qmc

from analysis.cost import episode_cost
from analysis.metrics import compute
from plant import NOMINAL_POS, NOMINAL_Q, NOMINAL_TFW, Plant
from sim import scenarios as S
from sim.run_sim import simulate

SEED = 2026
N_GLOBAL, N_LOCAL = 48, 15            # + candidate 0 = 64 closed-loop evaluations on the tuning set
DP_MIN, DP_MAX = 10.0, 150.0          # kPa, range of the dp setpoint reset (pump curve allows ~0-270)

# ---------------------------------------------------------------- stage 1: bump tests
BUMPS = {  # loop: (actuator index, step size, measured signal, duration s)
    "rack": (2, -0.10, "T_gpu", 400),
    "prim": (1, -0.10, "T_cdu_sup", 600),
    "pump": (0, +0.05, "dp_hdr", 60),
}


def bump_test(loop: str, t_step: float = 10.0):
    idx, du, sig, dur = BUMPS[loop]
    pl = Plant()
    pl.reset(NOMINAL_POS, NOMINAL_Q, NOMINAL_TFW)
    y0 = pl.measure()[sig]
    y0 = float(np.atleast_1d(y0)[0])
    t, y = [], []
    for k in range(int(dur)):
        cmd = np.array(NOMINAL_POS, float)
        if k >= t_step:
            cmd[idx] += du
        m = pl.step(cmd, NOMINAL_Q, NOMINAL_TFW)
        t.append(pl.t)
        y.append(float(np.atleast_1d(m[sig])[0]))
    return np.array(t), np.array(y) - y0, du, t_step


def fopdt(t, k, tau, theta, t_step):
    s = np.clip(t - t_step - theta, 0, None)
    return k * (1 - np.exp(-s / max(tau, 1e-6)))


def fit_fopdt(loop: str) -> dict:
    t, dy, du, t_step = bump_test(loop)
    res = least_squares(lambda q: fopdt(t, q[0], q[1], q[2], t_step) - dy,
                        x0=[dy[-1], 20.0, 2.0], bounds=([-np.inf, 0.05, 0.0], [np.inf, 1e4, 120.0]))
    k, tau, theta = res.x
    rmse = float(np.sqrt(np.mean(res.fun ** 2)))
    return dict(k=float(k / du), tau=float(tau), theta=float(theta), rmse=rmse, step=du)


def simc(fit: dict, dt: float = 1.0) -> tuple[float, float]:
    """SIMC PI with a 'smooth' closed-loop time constant.

    The direct paths (valve -> flow -> temperature) carry no transport delay, so the fitted theta is ~0 and
    tight SIMC (tau_c = theta) would give gains that chatter on sensor noise. Effective delay = fitted theta
    + one sample (computation and hold); tau_c = max(theta_eff, tau / 2) (SIMC's smoother setting).
    """
    theta = fit["theta"] + dt
    tau_c = max(theta, fit["tau"] / 2)
    Kc = fit["tau"] / (abs(fit["k"]) * (tau_c + theta))
    Ti = min(fit["tau"], 4 * (tau_c + theta))      # for a near-static loop (pump -> dp) this is ~ pure integral
    return float(Kc), float(Ti)


# ---------------------------------------------------------------- gain-scheduling check
def static_gain_table(idx: int, signal: str, grid=np.linspace(0.15, 1.0, 18)) -> dict:
    """Steady-state |d(signal)/d(position)| across the stroke at nominal load (design plant).

    Used for gain scheduling: g_ref is the gain at the nominal position, where the bump test was made.
    """
    from plant import values
    from plant.model import make_layout, outputs, steady_state

    p = values()
    lay = make_layout(p)
    d = np.append(NOMINAL_Q, NOMINAL_TFW)

    def y(v):
        pos = np.array(NOMINAL_POS, float)
        pos[idx] = v
        out = outputs(steady_state(pos, d, p, lay), pos, d, p, lay)[signal]
        return float(np.atleast_1d(out)[0])

    g = [abs(y(min(v + 0.02, 1.0)) - y(v - 0.02)) / (min(v + 0.02, 1.0) - (v - 0.02)) for v in grid]
    ref = NOMINAL_POS[idx]
    g_ref = abs(y(ref + 0.02) - y(ref - 0.02)) / 0.04
    return dict(pos=[float(v) for v in grid], gain=[float(x) for x in g], g_ref=float(g_ref))


def gain_spread(table: dict, lo: float = 0.3, hi: float = 1.0) -> float:
    g = [x for v, x in zip(table["pos"], table["gain"]) if lo <= v <= hi]
    return float(max(g) / min(g))


# ---------------------------------------------------------------- stage 3: search
DIMS = {"v1": 12, "v2": 14}


def candidate_from(base: dict, x: np.ndarray, version: str = "v1") -> dict:
    """x in [0, 1]^12 (v1) or ^14 (v2) -> a full controller config (log-uniform multipliers on SIMC gains)."""
    lg = lambda u, lo, hi: float(np.exp(np.log(lo) + u * (np.log(hi) - np.log(lo))))  # noqa: E731
    lin = lambda u, lo, hi: float(lo + u * (hi - lo))                                 # noqa: E731
    cfg = dict(
        rack_Kc=base["rack_Kc"] * lg(x[0], 0.25, 2.0), rack_Ti=base["rack_Ti"] * lg(x[1], 0.5, 4.0),
        pump_Kc=base["pump_Kc"] * lg(x[2], 0.25, 2.0), pump_Ti=base["pump_Ti"] * lg(x[3], 0.5, 4.0),
        prim_Kc=base["prim_Kc"] * lg(x[4], 0.25, 2.0), prim_Ti=base["prim_Ti"] * lg(x[5], 0.5, 4.0),
        reset_Kc=lg(x[6], 5.0, 80.0), reset_Ti=lg(x[7], 60.0, 600.0),
        T_gpu_sp=lin(x[8], 72.0, 82.0), valve_target=lin(x[9], 0.75, 0.95), T_sup_sp=lin(x[10], 33.0, 40.0),
        dp_min=DP_MIN, dp_max=DP_MAX, gain_schedule=bool(x[11] >= 0.5),
    )
    if version == "v2":
        cfg.update(req_gain=lg(x[12], 0.02, 0.5), req_band=lin(x[13], 0.5, 5.0))
    return cfg


SEARCH_SPACE = {
    "rack_Kc, pump_Kc, prim_Kc": "SIMC value x 0.25 to 2 (log-uniform)",
    "rack_Ti, pump_Ti, prim_Ti": "SIMC value x 0.5 to 4 (log-uniform)",
    "reset_Kc": "5 to 80 kPa per unit valve opening (log-uniform)",
    "reset_Ti": "60 to 600 s (log-uniform)",
    "T_gpu_sp": "72 to 82 C", "valve_target": "0.75 to 0.95", "T_sup_sp": "33 to 40 C",
    "gain_schedule": "on or off (valve-position scheduling of the rack and primary loops)",
    "req_gain (v2 only)": "0.02 to 0.5 per K of excess temperature (log-uniform)",
    "req_band (v2 only)": "0.5 to 5 K above T_gpu_sp before a rack starts requesting",
}


def evaluate(cfg: dict, schedules: dict, version: str) -> dict:
    """Robust objective (decision D8): shared cost summed over the tuning scenarios, averaged over the nominal
    plant and the seeded perturbed tuning plants (sensor-noise seed 0)."""
    from controllers.pid import CDUPID
    from sim.uncertainty import tuning_plants

    per_plant = []
    for ov in tuning_plants():
        per = {}
        for sc in S.tuning_set():
            m = compute(simulate(CDUPID(cfg, schedules, version), sc, seed=0, plant_overrides=ov))
            per[sc.name] = dict(J=episode_cost(m), peak_T=m["peak_T"], Ks_above=m["Ks_above"])
        per_plant.append(per)
    J = float(np.mean([sum(v["J"] for v in per.values()) for per in per_plant]))
    return dict(J=J, per_scenario=per_plant[0], per_plant=per_plant)


def _eval_x(args):
    base, schedules, version, x = args
    cfg = candidate_from(base, np.asarray(x), version)
    return cfg, evaluate(cfg, schedules, version)


def search(base: dict, schedules: dict, version: str = "v1", workers: int | None = None) -> dict:
    """Same seed and budget for every version, so v1 and v2 get the same tuning effort."""
    d = DIMS[version]
    rng = np.random.default_rng(SEED)
    mid = np.full(d, 0.5)
    mid[11] = 0.0                                              # SIMC candidate: no scheduling
    mid[[0, 2, 4]] = np.log(1 / 0.25) / np.log(2 / 0.25)       # multiplier exactly 1 on the SIMC Kc
    mid[[1, 3, 5]] = np.log(1 / 0.5) / np.log(4 / 0.5)         # and on the SIMC Ti
    X = [mid] + list(qmc.LatinHypercube(d=d, seed=rng).random(N_GLOBAL))
    workers = workers or min(8, os.cpu_count() or 1)
    with ProcessPoolExecutor(workers) as ex:
        results = list(ex.map(_eval_x, [(base, schedules, version, x) for x in X]))
    best = int(np.argmin([r[1]["J"] for r in results]))
    xb = X[best]
    X_local = [np.clip(xb + rng.normal(0, 0.08, d), 0, 1) for _ in range(N_LOCAL)]
    for xl in X_local:
        xl[11] = xb[11]                                        # local stage keeps the schedule choice
    with ProcessPoolExecutor(workers) as ex:
        results += list(ex.map(_eval_x, [(base, schedules, version, x) for x in X_local]))
    X += X_local
    best = int(np.argmin([r[1]["J"] for r in results]))
    return dict(best_index=best, best_cfg=results[best][0], best_eval=results[best][1],
                history=[dict(index=i, stage="simc" if i == 0 else ("global" if i <= N_GLOBAL else "local"),
                              J=r[1]["J"]) for i, r in enumerate(results)],
                simc_eval=results[0][1])
