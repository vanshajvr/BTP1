"""Plant core: state layout, one-step update, measurements, steady state, linearization.

Conventions
- Actuator positions `pos` = [pump speed w, primary valve v, rack valves u1..u4], all 0..1.
- Commands `cmd` have the same order; actuators move toward them under rate limits.
- Disturbances `d` = [Q1..Q4 (kW), T_fw (C)].
- State `x` (no actuators): [Tj(4), Tc(4), Tsup, supply-pipe buffer(n_sup), return-pipe buffer(n_ret)].
  Buffers hold temperatures in transit; element 0 is the oldest. A pipe of delay theta
  has round(theta/dt)+1 cells and its outlet is the mean of the two oldest cells, so the
  delay seen over a step is centred on theta (holding one cell would give theta - dt/2
  and make the loop dt too short).

The pure functions (`apply_actuators`, `advance`, `outputs`) are what the MPC and RL
code should build on. `Plant` is a thin stateful wrapper for simulation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import hydraulics as hyd
from . import thermal as th
from .params import N_RACKS, values

CMD_NAMES = ("pump", "primary_valve") + tuple(f"rack_valve_{i + 1}" for i in range(N_RACKS))
DIST_NAMES = tuple(f"Q{i + 1}" for i in range(N_RACKS)) + ("T_fw",)
N_CMD = len(CMD_NAMES)

# Signals a real CDU/rack installation can measure. Controllers may use only these.
SENSORS = ("T_gpu", "T_rack_in", "T_rack_out", "T_cdu_sup", "T_cdu_ret", "m_rack", "m_total",
           "dp_hdr", "pos", "Q_rack", "T_fw")


@dataclass(frozen=True)
class Layout:
    dt: float
    substeps: int
    n_sup: int
    n_ret: int

    @property
    def Tj(self): return slice(0, N_RACKS)
    @property
    def Tc(self): return slice(N_RACKS, 2 * N_RACKS)
    @property
    def Tsup(self): return 2 * N_RACKS
    @property
    def sup(self): return slice(2 * N_RACKS + 1, 2 * N_RACKS + 1 + self.n_sup)
    @property
    def ret(self):
        s = 2 * N_RACKS + 1 + self.n_sup
        return slice(s, s + self.n_ret)
    @property
    def n(self): return 2 * N_RACKS + 1 + self.n_sup + self.n_ret


def make_layout(p: dict, dt: float = 1.0, substeps: int = 2) -> Layout:
    k_sup, k_ret = round(p["theta_sup"] / dt), round(p["theta_ret"] / dt)
    if k_sup < 1 or k_ret < 1:
        raise ValueError("dt larger than a transport delay")
    return Layout(dt=dt, substeps=substeps, n_sup=k_sup + 1, n_ret=k_ret + 1)


def pipe_outlet(buf: np.ndarray) -> float:
    """Temperature leaving a pipe over the current step (mean of the two oldest cells)."""
    return 0.5 * (buf[0] + buf[1])


def actuator_limits(p: dict):
    lo = np.array([p["w_min"], p["v_min"]] + [p["u_min"]] * N_RACKS)
    hi = np.array([p["w_max"], p["v_max"]] + [p["u_max"]] * N_RACKS)
    rate = np.array([p["w_rate"], p["v_rate"]] + [p["u_rate"]] * N_RACKS)
    return lo, hi, rate


def apply_actuators(pos: np.ndarray, cmd: np.ndarray, p: dict, dt: float) -> np.ndarray:
    """Clip the command to range, then move toward it no faster than the rate limit."""
    lo, hi, rate = actuator_limits(p)
    target = np.clip(np.asarray(cmd, float), lo, hi)
    return pos + np.clip(target - pos, -rate * dt, rate * dt)


def advance(x: np.ndarray, pos: np.ndarray, d: np.ndarray, p: dict, lay: Layout) -> np.ndarray:
    """One step of length dt with actuator positions `pos` held over the step."""
    w, v, u = pos[0], pos[1], pos[2:]
    Q, T_fw = d[:N_RACKS], d[N_RACKS]
    h = hyd.secondary(w, u, p)
    mp = hyd.primary_flow(v, p)

    T_in = pipe_outlet(x[lay.sup])             # coolant arriving at the racks this step
    Tj, Tc = x[lay.Tj].copy(), x[lay.Tc].copy()
    hs = lay.dt / lay.substeps
    for _ in range(lay.substeps):              # explicit Euler sub-steps on the rack lumps
        dTj, dTc = th.rack_derivatives(Tj, Tc, T_in, Q, h.mi, p)
        Tj += hs * dTj
        Tc += hs * dTc
    T_ret_mix = th.mixed_return(Tc, h.mi)

    ret = x[lay.ret]
    hx = th.heat_exchanger(h.m, mp, pipe_outlet(ret), T_fw, p)
    a = 1.0 - np.exp(-lay.dt / p["tau_hx"])    # exact discretisation of the first-order lag
    Tsup = x[lay.Tsup] + a * (hx.T_out_s - x[lay.Tsup])

    xn = np.empty_like(x)
    xn[lay.Tj], xn[lay.Tc], xn[lay.Tsup] = Tj, Tc, Tsup
    xn[lay.sup] = np.append(x[lay.sup][1:], Tsup)
    xn[lay.ret] = np.append(ret[1:], T_ret_mix)
    return xn


def outputs(x: np.ndarray, pos: np.ndarray, d: np.ndarray, p: dict, lay: Layout) -> dict:
    """Every signal at state x (sensors plus hidden diagnostics such as HX effectiveness)."""
    h = hyd.secondary(pos[0], pos[2:], p)
    mp = hyd.primary_flow(pos[1], p)
    T_fw = d[N_RACKS]
    T_cdu_ret = pipe_outlet(x[lay.ret])
    hx = th.heat_exchanger(h.m, mp, T_cdu_ret, T_fw, p)
    return dict(
        T_gpu=x[lay.Tj].copy(), T_rack_out=x[lay.Tc].copy(), T_rack_in=float(pipe_outlet(x[lay.sup])),
        T_cdu_sup=float(x[lay.Tsup]), T_cdu_ret=float(T_cdu_ret),
        m_rack=h.mi.copy(), m_total=h.m, dp_hdr=h.dp_hdr, pos=pos.copy(),
        Q_rack=d[:N_RACKS].copy(), T_fw=float(T_fw),
        # hidden / derived (not sensors)
        m_primary=mp, q_hx=hx.q, eps_hx=hx.eps, T_fw_ret=hx.T_out_p,
        P_pump=h.p_pump, P_fw_pump=hyd.facility_pump_power(mp, p),
        P_chiller=th.chiller_power(hx.q, T_fw, p),
    )


def steady_state(pos, d, p: dict, lay: Layout, tol: float = 1e-10, max_steps: int = 50_000) -> np.ndarray:
    """Equilibrium state for fixed actuator positions and disturbances, by forward iteration."""
    pos, d = np.asarray(pos, float), np.asarray(d, float)
    x = np.full(lay.n, d[N_RACKS] + 5.0)
    for _ in range(max_steps):
        xn = advance(x, pos, d, p, lay)
        if np.max(np.abs(xn - x)) < tol:
            return xn
        x = xn
    raise RuntimeError("steady state not reached; check positions and loads")


def linearize(x, pos, d, p: dict, lay: Layout, eps_x: float = 1e-4, eps_u: float = 1e-5):
    """Central-difference Jacobians of `advance`: x+ ~ A dx + B dpos + E dd (about x, pos, d)."""
    x, pos, d = (np.asarray(z, float) for z in (x, pos, d))

    def jac(f, z, e):
        J = np.empty((lay.n, z.size))
        for j in range(z.size):
            zp, zm = z.copy(), z.copy()
            zp[j] += e
            zm[j] -= e
            J[:, j] = (f(zp) - f(zm)) / (2 * e)
        return J

    A = jac(lambda z: advance(z, pos, d, p, lay), x, eps_x)
    B = jac(lambda z: advance(x, z, d, p, lay), pos, eps_u)
    E = jac(lambda z: advance(x, pos, z, p, lay), d, eps_x)
    return A, B, E


class Plant:
    """Stateful wrapper: `reset` to an equilibrium, then `step` with commands and disturbances."""

    def __init__(self, params: dict | None = None, dt: float = 1.0, substeps: int = 2):
        self.p = params if params is not None else values()
        self.lay = make_layout(self.p, dt, substeps)
        self.x = np.zeros(self.lay.n)
        self.pos = np.zeros(N_CMD)
        self.d = np.zeros(N_RACKS + 1)
        self.t = 0.0
        self.stuck: dict[int, float] = {}   # actuator index -> frozen position (fault, hidden from controllers)

    def reset(self, pos, Q, T_fw) -> dict:
        lo, hi, _ = actuator_limits(self.p)
        self.pos = np.clip(np.asarray(pos, float), lo, hi)
        self.d = np.append(np.asarray(Q, float), T_fw)
        self.x = steady_state(self.pos, self.d, self.p, self.lay)
        self.t = 0.0
        self.stuck = {}
        return self.measure()

    def stick(self, index: int) -> None:
        """Fault: actuator `index` freezes at its current position."""
        self.stuck[index] = float(self.pos[index])

    def step(self, cmd, Q, T_fw) -> dict:
        self.d = np.append(np.asarray(Q, float), T_fw)
        self.pos = apply_actuators(self.pos, cmd, self.p, self.lay.dt)
        for i, v in self.stuck.items():
            self.pos[i] = v
        self.x = advance(self.x, self.pos, self.d, self.p, self.lay)
        self.t += self.lay.dt
        return self.measure()

    def measure(self) -> dict:
        """Sensor values only. Noise is added by the simulation harness (Phase 2), not here."""
        out = outputs(self.x, self.pos, self.d, self.p, self.lay)
        return {k: out[k] for k in SENSORS}

    def diagnostics(self) -> dict:
        """All signals including hidden ones. For tests, plots and metrics, never for controllers."""
        return outputs(self.x, self.pos, self.d, self.p, self.lay)
