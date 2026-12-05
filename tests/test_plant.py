"""Phase 1 gate: physics checks on the plant model. Run with `pytest -q`."""
import numpy as np
import pytest

from plant import NOMINAL_POS, NOMINAL_Q, NOMINAL_TFW, N_RACKS, Plant, values
from plant import hydraulics as hyd
from plant import thermal as th
from plant.model import actuator_limits, advance, linearize, make_layout, outputs, steady_state

P = values()
RNG = np.random.default_rng(0)
D_NOM = np.append(NOMINAL_Q, NOMINAL_TFW)
POS_NOM = np.array(NOMINAL_POS)


def random_pos(n=200):
    lo, hi, _ = actuator_limits(P)
    return lo + RNG.random((n, len(lo))) * (hi - lo)


# ---------------- hydraulics ----------------
def test_flow_split_sums_to_total():
    for pos in random_pos():
        h = hyd.secondary(pos[0], pos[2:], P)
        assert np.isclose(h.mi.sum(), h.m, rtol=1e-12)


def test_branches_see_same_header_dp():
    for pos in random_pos(50):
        h = hyd.secondary(pos[0], pos[2:], P)
        assert np.allclose(hyd.branch_K(pos[2:], P) * h.mi ** 2, h.dp_hdr, rtol=1e-10)


def test_pump_curve_balance():
    for pos in random_pos(50):
        h = hyd.secondary(pos[0], pos[2:], P)
        assert np.isclose(h.dp_pump, P["kc"] * h.m ** 2 + h.dp_hdr, rtol=1e-10)


def test_equal_valves_give_equal_flows():
    h = hyd.secondary(0.8, np.full(N_RACKS, 0.55), P)
    assert np.allclose(h.mi, h.mi[0], rtol=1e-12)


def test_opening_one_valve_steals_flow_from_others():
    base = hyd.secondary(0.7, np.full(N_RACKS, 0.7), P)
    opened = hyd.secondary(0.7, np.array([1.0, 0.7, 0.7, 0.7]), P)
    assert opened.mi[0] > base.mi[0]
    assert np.all(opened.mi[1:] < base.mi[1:])
    assert opened.m > base.m                     # total still rises (lower system resistance)


def test_flow_and_power_rise_with_pump_speed():
    u = np.full(N_RACKS, 0.7)
    hs = [hyd.secondary(w, u, P) for w in np.linspace(0.3, 1.0, 8)]
    assert all(b.m > a.m and b.p_pump > a.p_pump for a, b in zip(hs, hs[1:]))
    assert all(h.p_pump > 0 for h in hs)


def test_primary_valve_equal_percentage():
    r = [hyd.primary_flow(v + 0.1, P) / hyd.primary_flow(v, P) for v in np.linspace(0, 0.9, 10)]
    assert np.allclose(r, r[0])                  # same % change per 0.1 stroke
    assert np.isclose(hyd.primary_flow(1.0, P), P["mp_max"])


# ---------------- thermal ----------------
def test_resistance_falls_with_flow():
    m = np.linspace(0.3, 6.0, 50)
    assert np.all(np.diff(th.resistance(m, P)) < 0)
    assert np.isclose(th.resistance(np.array([P["mref"]]), P)[0], P["R0"])


def test_hx_effectiveness_bounds_and_second_law():
    for _ in range(500):
        ms, mp = RNG.uniform(0.5, 25, 2)
        r = th.heat_exchanger(ms, mp, 45.0, 30.0, P)
        assert 0.0 <= r.eps <= 1.0
        assert r.T_out_s >= 30.0 - 1e-9          # never cooled below the cold inlet
        assert r.T_out_p <= 45.0 + 1e-9          # facility water never heated above the hot inlet
        assert np.isclose(ms * P["cp"] * (45.0 - r.T_out_s), mp * P["cp"] * (r.T_out_p - 30.0))


def test_hx_ua_equals_ua0_at_reference_flows():
    r = th.heat_exchanger(P["ms_ref"], P["mp_ref"], 40.0, 30.0, P)
    assert np.isclose(r.ua, P["UA0"])


# ---------------- whole plant ----------------
@pytest.mark.parametrize("pos", [POS_NOM, np.array([0.9, 0.5, 0.3, 1.0, 0.6, 0.8])])
def test_steady_state_energy_balance(pos):
    q = np.array([120.0, 80.0, 100.0, 60.0])
    d = np.append(q, 28.0)
    lay = make_layout(P)
    x = steady_state(pos, d, P, lay)
    out = outputs(x, pos, d, P, lay)
    assert np.isclose(out["q_hx"], q.sum(), rtol=1e-6)                      # IT heat = heat rejected
    assert np.allclose(out["m_rack"] * P["cp"] * (out["T_rack_out"] - out["T_rack_in"]), q, rtol=1e-6)
    assert np.isclose(out["T_rack_in"], out["T_cdu_sup"], atol=1e-8)        # no losses in pipes


def test_equilibrium_drift_is_zero():
    pl = Plant()
    pl.reset(NOMINAL_POS, NOMINAL_Q, NOMINAL_TFW)
    x0 = pl.x.copy()
    for _ in range(600):
        pl.step(NOMINAL_POS, NOMINAL_Q, NOMINAL_TFW)
    assert np.max(np.abs(pl.x - x0)) < 1e-8


def test_rate_and_range_limits():
    pl = Plant()
    pl.reset(NOMINAL_POS, NOMINAL_Q, NOMINAL_TFW)
    _, _, rate = actuator_limits(P)
    prev = pl.pos.copy()
    for _ in range(40):
        pl.step([2.0, -1.0, 0.0, 5.0, 0.0, 5.0], NOMINAL_Q, NOMINAL_TFW)   # out-of-range commands
        assert np.all(np.abs(pl.pos - prev) <= rate * pl.lay.dt + 1e-12)
        prev = pl.pos.copy()
    lo, hi, _ = actuator_limits(P)
    assert np.all(pl.pos >= lo - 1e-12) and np.all(pl.pos <= hi + 1e-12)
    assert np.isclose(pl.pos[0], 1.0) and np.isclose(pl.pos[2], P["u_min"])


@pytest.mark.parametrize("m", [9.6, 4.8, 14.0])
def test_pipe_mean_transit_time_is_mass_over_flow(m):
    """Unit step at a pipe inlet: the area above the outlet response equals the mean transit time M / m."""
    from plant.model import pipe_step, transit_time
    M, h = P["M_sup"], 0.05
    cells = np.zeros(int(P["n_cells"]))
    area, t = 0.0, 0.0
    while t < 20 * M / m:
        cells = pipe_step(cells, 1.0, m, M, h)
        area += (1.0 - cells[-1]) * h
        t += h
    assert np.isclose(area, transit_time(m, M), rtol=0.01)


def first_arrival(w, frac):
    """Seconds until a rack-1 load step moves the rack inlet temperature by `frac` of its final change."""
    pos = list(NOMINAL_POS)
    pos[0] = w
    pl = Plant()
    m0 = pl.reset(pos, NOMINAL_Q, NOMINAL_TFW)
    q = list(NOMINAL_Q)
    q[0] = 160.0
    tin = np.array([pl.step(pos, q, NOMINAL_TFW)["T_rack_in"] for _ in range(900)]) - m0["T_rack_in"]
    return int(np.argmax(np.abs(tin) >= frac * abs(tin[-1]))) + 1


def test_loop_delay_grows_when_the_pump_slows():
    """Decision D5: the recirculation delay is mass / flow, so lean pumping makes the loop slower."""
    fast, slow = first_arrival(0.7, 0.10), first_arrival(0.4, 0.10)
    assert slow > 1.4 * fast, (fast, slow)


def test_nothing_arrives_well_before_the_transit_time():
    """Tanks in series: almost no response in the first quarter of the nominal 24 s round trip."""
    assert first_arrival(0.7, 0.01) > 12


def simulate_spike(dt, substeps):
    pl = Plant(dt=dt, substeps=substeps)
    pl.reset(NOMINAL_POS, NOMINAL_Q, NOMINAL_TFW)
    n = round(600 / dt)
    tj = np.empty(n)
    for k in range(n):
        t = k * dt                                # input held over [t, t + dt)
        q = list(NOMINAL_Q)
        if 60 <= t < 360:
            q[0] = 160.0
        cmd = list(NOMINAL_POS)
        if t >= 200:
            cmd[1] = 0.6                          # primary valve move during the spike
        tj[k] = pl.step(cmd, q, NOMINAL_TFW)["T_gpu"][0]
    return tj


def test_time_step_convergence():
    """dt = 1 s against a dt = 0.125 s reference over a 600 s spike + valve move (peak ~90 C)."""
    ref = simulate_spike(0.125, 8)[7::8]          # same time instants
    err1 = np.max(np.abs(simulate_spike(1.0, 2) - ref))
    err05 = np.max(np.abs(simulate_spike(0.5, 2)[1::2] - ref))
    assert err1 < 0.15                            # K
    assert err05 < 0.6 * err1                     # error shrinks with dt (first order or better)


def test_rack_step_time_constant_in_design_range():
    """Rack-load step: GPU lump 63 % time should be of order Cj*R (12 s) to tens of seconds."""
    pl = Plant()
    m0 = pl.reset(NOMINAL_POS, NOMINAL_Q, NOMINAL_TFW)
    q = list(NOMINAL_Q)
    q[0] = 120.0
    tj = np.array([pl.step(NOMINAL_POS, q, NOMINAL_TFW)["T_gpu"][0] for _ in range(400)])
    rise = tj - m0["T_gpu"][0]
    t63 = np.argmax(rise >= 0.63 * rise[-1]) + 1
    assert 8 <= t63 <= 40, t63


def test_linearization_error_small():
    lay = make_layout(P)
    x0 = steady_state(POS_NOM, D_NOM, P, lay)
    A, B, E = linearize(x0, POS_NOM, D_NOM, P, lay)
    dpos = np.array([0.03, -0.03, 0.03, -0.03, 0.0, 0.0])
    dd = np.array([10.0, 0, 0, 0, 0.5])
    x_nl, dx_lin = x0.copy(), np.zeros_like(x0)
    for _ in range(60):                            # 60 s open-loop prediction
        x_nl = advance(x_nl, POS_NOM + dpos, D_NOM + dd, P, lay)
        dx_lin = A @ dx_lin + B @ dpos + E @ dd
    err = np.abs((x_nl - x0) - dx_lin)
    assert err.max() < 0.05 * np.abs(x_nl - x0).max()          # within 5 % of the response


def test_measurements_expose_no_hidden_state():
    """Ground rule: controllers see sensors only (no HX effectiveness, true parameters, power truth)."""
    pl = Plant()
    m = pl.reset(NOMINAL_POS, NOMINAL_Q, NOMINAL_TFW)
    hidden = {"eps_hx", "q_hx", "m_primary", "T_fw_ret", "P_pump", "P_fw_pump", "P_chiller"}
    assert hidden.isdisjoint(m) and hidden <= set(pl.diagnostics())
