"""Metrics computed from TRUE plant signals in a RunLog (never from the noisy measurements).

Safety and thermal transients are the headline; energy is reported but expected to differ little.
"""
from __future__ import annotations

import numpy as np


def turning_points(x: np.ndarray) -> np.ndarray:
    """Endpoints plus every local extremum (plateaus collapsed)."""
    x = np.asarray(x, float)
    x = x[np.insert(np.diff(x) != 0, 0, True)]
    if x.size < 3:
        return x
    d = np.diff(x)
    keep = np.insert(d[1:] * d[:-1] < 0, 0, True)
    return np.append(x[:-1][keep], x[-1])


def rainflow(x: np.ndarray) -> list[tuple[float, float]]:
    """Rainflow cycle counting (three-point method, ASTM E1049-85 sec. 5.4.4).

    Returns (range, count) pairs; count is 1.0 for a full cycle and 0.5 for a half cycle.
    """
    stack, out = [], []
    for v in turning_points(x):
        stack.append(v)
        while len(stack) >= 3:
            X, Y = abs(stack[-1] - stack[-2]), abs(stack[-2] - stack[-3])
            if X < Y:
                break
            if len(stack) == 3:
                out.append((Y, 0.5))
                stack.pop(0)
            else:
                out.append((Y, 1.0))
                last = stack.pop()
                stack.pop()
                stack.pop()
                stack.append(last)
    out += [(abs(b - a), 0.5) for a, b in zip(stack, stack[1:])]
    return out


def thermal_cycles(T: np.ndarray, threshold: float) -> tuple[float, float]:
    """(cycles with range >= threshold summed over racks, largest range on any rack)."""
    n, biggest = 0.0, 0.0
    for r in range(T.shape[1]):
        cyc = rainflow(T[:, r])
        n += sum(c for rng_, c in cyc if rng_ >= threshold)
        biggest = max([biggest] + [rng_ for rng_, _ in cyc])
    return n, biggest


def compute(log, T_limit: float = 85.0, cycle_threshold: float = 2.0, warmup_s: float = 120.0) -> dict:
    """warmup_s: the first 120 s are excluded (each controller moves from the common nominal start to
    its own operating point; scenario events start at or after 120 s)."""
    dt = log.dt
    k0 = int(round(warmup_s / dt))
    T = log["T_gpu"][k0:]
    over = np.clip(T - T_limit, 0, None)
    pos = log["pos"]
    travel = np.abs(np.diff(pos[max(k0 - 1, 0):], axis=0)).sum(axis=0)   # moves inside the scored window
    n_cyc, max_swing = thermal_cycles(T, cycle_threshold)
    kwh = lambda P: float(np.sum(P[k0:]) * dt / 3600.0)  # noqa: E731
    cs = log["compute_s"]
    return dict(
        controller=log.controller, scenario=log.scenario, split=log.split, seed=log.seed,
        peak_T=float(T.max()),
        mean_T=float(T.mean()),
        rack_s_above=float((T > T_limit).sum() * dt),       # rack-seconds above the limit
        Ks_above=float(over.sum() * dt),                    # integral of overshoot, K s
        cycles_ge_thr=n_cyc,                                # rainflow cycles >= threshold, all racks
        max_swing=max_swing,                                # largest rainflow range, K
        E_pump_kWh=kwh(log["P_pump"]),
        E_fw_pump_kWh=kwh(log["P_fw_pump"]),
        E_chiller_kWh=kwh(log["P_chiller"]),
        E_cooling_kWh=kwh(log["P_pump"] + log["P_fw_pump"] + log["P_chiller"]),
        travel_pump=float(travel[0]), travel_primary=float(travel[1]), travel_racks=float(travel[2:].sum()),
        compute_ms_mean=float(cs.mean() * 1e3), compute_ms_p95=float(np.percentile(cs, 95) * 1e3),
        compute_ms_max=float(cs.max() * 1e3),
    )
