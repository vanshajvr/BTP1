"""Phase 4 gate: MPC checks. Closed-loop checks use TUNING scenarios only."""
import numpy as np
import pytest

from analysis.cost import episode_cost
from analysis.metrics import compute
from controllers.mpc import CONFIG_PATH, MPC
from plant import NOMINAL_POS, NOMINAL_Q, NOMINAL_TFW, Plant, values
from plant.model import advance
from sim import scenarios as S
from sim.interface import make_context
from sim.run_sim import simulate

pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")


def tuning(name):
    return next(s for s in S.tuning_set() if s.name == name)


@pytest.fixture(scope="module")
def spike_run():
    c = MPC()
    lg = simulate(c, tuning("tune_spike"), seed=0)
    return c, lg


@pytest.mark.parametrize("size, tol", [(0.005, 0.02), (0.05, 0.12)])
def test_linear_prediction_matches_the_nonlinear_model(size, tol):
    """60 s prediction for a held move of each actuator, against the design model run nonlinearly.

    Small moves check that model and linearisation are right (error ~1 %); 0.05 moves show the
    nonlinearity the MPC lives with between re-linearisations (6-9 %).
    """
    pl = Plant()
    meas = pl.reset(NOMINAL_POS, NOMINAL_Q, NOMINAL_TFW)
    c = MPC()
    c.reset(meas, make_context(1.0, 60))
    x0, u0 = c.obs.x.copy(), np.array(NOMINAL_POS, float)
    d0 = np.append(NOMINAL_Q, NOMINAL_TFW)
    yfree, G = c.predict_matrices(x0, u0, d0, None)
    last = slice((c.Nc - 1) * 6, c.Nc * 6)                  # the block held to the end of the horizon
    for a in range(6):
        du = np.zeros(6)
        du[a] = size * (-1 if a in (1, 2) else 1)
        y_lin = (yfree + G[:, last] @ du).reshape(c.Np, 4)
        x, y_nl = x0.copy(), []
        for k in range(c.Np * c.Ts):
            x = advance(x, u0 + du if k >= (c.Nc - 1) * c.Ts else u0, d0, c.p, c.lay)
            if (k + 1) % c.Ts == 0:
                y_nl.append(x[c.lay.Tj].copy())
        y_nl = np.array(y_nl)
        resp = np.abs(y_nl - y_nl[0]).max()
        assert np.abs(y_lin - y_nl).max() < tol * resp, (a, size)


def test_no_qp_failures_and_fast_solves(spike_run):
    c, _ = spike_run
    assert c.failures == 0
    assert np.percentile(c.solve_times, 95) < 0.5          # well inside the 5 s decision interval
    assert max(c.solve_times) < 2.5


def test_commands_change_only_every_5_s(spike_run):
    """Decision D2: a new command every 5 plant steps, held in between."""
    _, lg = spike_run
    changes = np.flatnonzero(np.any(np.diff(lg["cmd"], axis=0) != 0, axis=1)) + 1
    assert np.all(changes % 5 == 0)


def test_closed_loop_stays_under_the_limit_on_the_spike(spike_run):
    _, lg = spike_run
    assert compute(lg)["Ks_above"] == 0.0


def test_design_model_never_sees_the_true_plant():
    c = MPC()
    simulate(c, tuning("tune_pump"), seed=0, plant_overrides={"H0": 0.9 * 270.0})
    assert c.p == values()                                   # nominal parameters, whatever the plant is


MISMATCH = {"UA0": 0.8 * 160.0, "R0": 1.2 * 0.20, "Cj": 1.2 * 60.0, "H0": 0.9 * 270.0}


def test_robust_to_model_mismatch():
    """Plant with weaker HX, worse cold plates, heavier racks and a worn pump than the MPC's model."""
    c = MPC()
    lg = simulate(c, tuning("tune_spike"), seed=0, plant_overrides=MISMATCH)
    m = compute(lg)
    assert c.failures == 0
    assert m["Ks_above"] == 0.0
    lim = 85.0 - c.cfg["margin"]
    assert lg["T_gpu"][-300:].max() < lim + 1.0               # offset-free: settles back near its target


def test_frozen_config_reproduces_a_tuning_score():
    if not CONFIG_PATH.exists():
        pytest.skip("MPC not frozen yet")
    import json
    fz = json.loads(CONFIG_PATH.read_text())
    assert fz["provenance"]["budget"]["total"] == len(fz["provenance"]["history"]) == 64
    assert fz["provenance"]["tuning_scenarios"] == [s.name for s in S.tuning_set()]
    from sim.uncertainty import same_plants, tuning_plants
    assert same_plants(fz["provenance"]["robust_tuning"]["plants"], tuning_plants())   # decision D8
    name = "tune_bursts"
    m = compute(simulate(MPC(fz["controller"]), tuning(name), seed=0))
    # The QP solver (OSQP) stops at a tolerance and its iterates depend on the platform's floating-point order,
    # so the same config scores ~1e-5 apart on different machines; 1e-3 still catches any real change.
    assert np.isclose(episode_cost(m), fz["provenance"]["best"]["per_scenario"][name]["J"], rtol=1e-3)
