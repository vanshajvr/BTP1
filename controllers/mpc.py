"""Model predictive control (Phase 4): reference implementation for the MPC strand.

Every Ts = 5 s (decision D2) the controller
1. takes its state estimate (observer below) and the design model (nominal parameters; it never sees
   faults or the true parameters),
2. linearises the plant one-step map around the current point (`plant.model.linearize`),
3. predicts the GPU temperatures over Np x Ts seconds for piecewise-constant commands (Nc moves, the last
   held to the end of the horizon), with the forecast loads and facility water,
4. solves a QP whose terms are the shared cost (analysis/cost.py): linearised pumping energy, overshoot
   above (T_limit - margin) through slack variables, actuator travel (L1), plus a small quadratic move
   penalty for smoothness; hard actuator ranges and rate limits,
5. applies the first move and holds it for Ts plant steps.

Observer: the design model runs alongside the plant, driven by the measured actuator positions, loads and
facility water; measured states (GPU, rack outlet, supply, rack inlet, CDU return temperatures) are pulled
toward the sensors with gain L, unmeasured pipe cells by linear interpolation of the inlet and outlet
corrections. Offset-free action: a per-rack heat bias and a facility-water bias are integrated from the
innovations, so steady model error (pump wear, wrong UA or R) does not leave a temperature offset.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import cvxpy as cp
import numpy as np

from plant import hydraulics as hyd
from plant import thermal as th
from plant.model import advance, linearize, make_layout
from plant.params import N_RACKS, values
from sim.interface import Controller

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "mpc.json"

DEFAULTS = dict(
    Ts=5,              # decision interval, plant steps (D2)
    Np=12,             # prediction horizon in decisions (60 s)
    Nc=3,              # free moves; the last one is held to the end of the horizon
    margin=3.0,        # K below the GPU limit where the soft constraint starts
    w_slack=5.0,       # multiplier on the shared overshoot price inside the horizon
    w_move=1e-3,       # quadratic move penalty (smoothness), per unit^2
    obs_gain=0.5,      # observer correction gain per second
    k_heat=0.5,        # heat-bias integrator, kW per K of GPU innovation per second
    k_fw=0.05,         # facility-water bias integrator, K per K of supply innovation per second
)


class Observer:
    def __init__(self, p: dict, lay, cfg: dict):
        self.p, self.lay, self.L = p, lay, cfg["obs_gain"]
        self.k_heat, self.k_fw = cfg["k_heat"], cfg["k_fw"]
        self.q_bias = np.zeros(N_RACKS)
        self.fw_bias = 0.0

    def d_eff(self, Q, T_fw) -> np.ndarray:
        return np.append(np.asarray(Q) + self.q_bias, T_fw + self.fw_bias)

    def init(self, meas: dict) -> None:
        lay = self.lay
        x = np.empty(lay.n)
        x[lay.Tj], x[lay.Tc], x[lay.Tsup] = meas["T_gpu"], meas["T_rack_out"], meas["T_cdu_sup"]
        x[lay.sup] = np.linspace(meas["T_cdu_sup"], meas["T_rack_in"], lay.n_sup)
        T_mix = th.mixed_return(meas["T_rack_out"], meas["m_rack"])
        x[lay.ret] = np.linspace(T_mix, meas["T_cdu_ret"], lay.n_ret)
        self.x = x
        self.last = (meas["pos"].copy(), meas["Q_rack"].copy(), float(meas["T_fw"]))

    def update(self, meas: dict) -> np.ndarray:
        lay, L = self.lay, self.L
        pos, Q, T_fw = self.last
        x = advance(self.x, pos, self.d_eff(Q, T_fw), self.p, lay)       # predict over the last second
        e_j = meas["T_gpu"] - x[lay.Tj]
        e_sup = meas["T_cdu_sup"] - x[lay.Tsup]
        self.q_bias += self.k_heat * e_j
        self.fw_bias += self.k_fw * e_sup
        x[lay.Tj] += L * e_j
        x[lay.Tc] += L * (meas["T_rack_out"] - x[lay.Tc])
        x[lay.Tsup] += L * e_sup
        n = lay.n_sup
        sup = x[lay.sup]
        sup += L * np.linspace(e_sup, meas["T_rack_in"] - sup[-1], n)
        ret = x[lay.ret]
        e_in = th.mixed_return(meas["T_rack_out"], meas["m_rack"]) - ret[0]
        ret += L * np.linspace(e_in, meas["T_cdu_ret"] - ret[-1], lay.n_ret)
        x[lay.sup], x[lay.ret] = sup, ret
        self.x = x
        self.last = (meas["pos"].copy(), meas["Q_rack"].copy(), float(meas["T_fw"]))
        return x


def pumping_power(pos: np.ndarray, p: dict) -> float:
    return hyd.secondary(pos[0], pos[2:], p).p_pump + hyd.facility_pump_power(hyd.primary_flow(pos[1], p), p)


class MPC(Controller):
    name = "mpc"

    def __init__(self, cfg: dict | None = None):
        base = dict(DEFAULTS)
        if cfg is None and CONFIG_PATH.exists():
            cfg = json.loads(CONFIG_PATH.read_text())["controller"]
        base.update(cfg or {})
        self.cfg = base
        self.p = values()                      # design model: nominal parameters only
        self.lay = make_layout(self.p)

    # ------------------------------------------------------------------ setup
    def reset(self, meas, ctx):
        super().reset(meas, ctx)
        c = self.cfg
        self.Ts, self.Np, self.Nc = int(c["Ts"]), int(c["Np"]), int(c["Nc"])
        self.obs = Observer(self.p, self.lay, c)
        self.obs.init(meas)
        self.k = 0
        self.cmd = meas["pos"].copy()
        self.solve_times, self.failures, self.fallbacks = [], 0, 0
        self._build_qp()

    def _build_qp(self):
        Nc, Np, nu = self.Nc, self.Np, 6
        ctx, c = self.ctx, self.cfg
        self.U = cp.Variable((Nc, nu))
        self.S = cp.Variable((Np, N_RACKS), nonneg=True)
        self.G = cp.Parameter((Np * N_RACKS, Nc * nu))
        self.yfree = cp.Parameter(Np * N_RACKS)
        self.gE = cp.Parameter(Nc * nu)          # energy gradient per block (kWh per unit), duration-weighted
        self.u0 = cp.Parameter(nu)
        lim = ctx.T_gpu_max - c["margin"]
        dU = cp.vec(self.U.T, order="F") - cp.hstack([self.u0] * Nc)     # deviations from the current position
        y = self.yfree + self.G @ dU
        moves = cp.vstack([self.U[0] - self.u0] + [self.U[b] - self.U[b - 1] for b in range(1, Nc)])
        w_over = 0.01 * c["w_slack"] * self.Ts          # shared overshoot price per K s, times step length
        obj = (self.gE @ cp.vec(self.U.T, order="F")
               + w_over * cp.sum(self.S)
               + 0.002 * cp.sum(cp.abs(moves))
               + c["w_move"] * cp.sum_squares(moves))
        rate = ctx.cmd_rate * self.Ts * ctx.dt
        cons = [cp.reshape(self.S, (Np * N_RACKS,), order="C") >= y - lim,
                self.U >= np.tile(ctx.cmd_lo, (Nc, 1)), self.U <= np.tile(ctx.cmd_hi, (Nc, 1)),
                cp.abs(moves) <= np.tile(rate, (Nc, 1))]
        self.prob = cp.Problem(cp.Minimize(obj), cons)

    # ------------------------------------------------------------------ prediction
    def predict_matrices(self, x0, u0, d0, forecast):
        """Free response and sensitivity of GPU temperatures (every Ts) to each block command."""
        lay, Ts, Np, Nc = self.lay, self.Ts, self.Np, self.Nc
        A, B, E = linearize(x0, u0, d0, self.p, lay)
        c0 = advance(x0, u0, d0, self.p, lay) - x0
        K = Np * Ts
        dd = np.zeros((K, N_RACKS + 1))
        if forecast is not None:
            f = np.asarray(forecast)[:K]
            f = np.vstack([f, np.repeat(f[-1:], K - len(f), axis=0)]) if len(f) < K else f
            dd = np.column_stack([f[:, :N_RACKS] + self.obs.q_bias, f[:, N_RACKS] + self.obs.fw_bias]) - d0
        z = np.zeros(lay.n)
        yfree = np.empty((Np, N_RACKS))
        for k in range(K):
            z = c0 + A @ z + E @ dd[k]
            if (k + 1) % Ts == 0:
                yfree[(k + 1) // Ts - 1] = x0[lay.Tj] + z[lay.Tj]
        # sensitivities: unit deviation of actuator a during block b (last block held to the end)
        G = np.zeros((Np, N_RACKS, Nc, 6))
        for b in range(Nc):
            k_on = b * Ts
            k_off = K if b == Nc - 1 else (b + 1) * Ts
            Z = np.zeros((lay.n, 6))
            for k in range(K):
                Z = A @ Z
                if k_on <= k < k_off:
                    Z = Z + B
                if (k + 1) % Ts == 0:
                    G[(k + 1) // Ts - 1, :, b, :] = Z[lay.Tj]
        return yfree.reshape(-1), G.reshape(Np * N_RACKS, Nc * 6)

    def energy_gradient(self, u0):
        """Linearised pumping energy (kWh) of each block command, per unit change of each actuator."""
        g = np.zeros(6)
        P0 = pumping_power(u0, self.p)
        for a in range(6):
            up = u0.copy()
            h = 1e-4 if up[a] + 1e-4 <= self.ctx.cmd_hi[a] else -1e-4
            up[a] += h
            g[a] = (pumping_power(up, self.p) - P0) / h
        dur = np.full(self.Nc, self.Ts * self.ctx.dt)
        dur[-1] = (self.Np - self.Nc + 1) * self.Ts * self.ctx.dt
        return np.concatenate([g * dt / 3600.0 for dt in dur])

    def _solve(self, solver, **kw) -> bool:
        try:
            self.prob.solve(solver=solver, **kw)
        except cp.error.SolverError:
            return False
        return self.prob.status in ("optimal", "optimal_inaccurate") and self.U.value is not None

    # ------------------------------------------------------------------ control
    def act(self, meas, forecast):
        x = self.obs.update(meas) if self.k > 0 else self.obs.x
        if self.k % self.Ts == 0:
            t0 = time.perf_counter()
            u0 = meas["pos"].copy()
            d0 = self.obs.d_eff(meas["Q_rack"], meas["T_fw"])
            yfree, G = self.predict_matrices(x, u0, d0, forecast)
            gE = self.energy_gradient(u0)
            if not (np.all(np.isfinite(yfree)) and np.all(np.isfinite(G)) and np.all(np.isfinite(gE))):
                ok = False                               # diverged estimate: hold the last command
            else:
                self.G.value, self.yfree.value = G, yfree
                self.gE.value, self.u0.value = gE, u0
                ok = self._solve(cp.OSQP, warm_start=True, eps_abs=1e-5, eps_rel=1e-5, max_iter=20000)
                if not ok:                               # hard step (e.g. start-up): interior-point retry
                    self.fallbacks += 1
                    ok = self._solve(cp.CLARABEL)
            if ok:
                self.cmd = np.clip(self.U.value[0], self.ctx.cmd_lo, self.ctx.cmd_hi)
            else:
                self.failures += 1                       # keep the last command
            self.solve_times.append(time.perf_counter() - t0)
        self.k += 1
        return self.cmd.copy()
