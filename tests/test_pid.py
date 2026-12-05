"""Phase 3 gate: PID checks. All closed-loop checks use TUNING scenarios (never the test set)."""
import numpy as np
import pytest

from analysis.cost import episode_cost, stage_cost
from analysis.metrics import compute
from controllers import pid_tuning as T
from controllers.pid import CONFIG_DIR, PI, VERSIONS, CDUPID, load_config, schedule_factor
from plant import NOMINAL_POS
from sim import scenarios as S
from sim.run_sim import simulate

FROZEN_VERSIONS = [v for v in VERSIONS if (CONFIG_DIR / f"pid_{v}.json").exists()]
FROZEN = load_config(FROZEN_VERSIONS[0])
per_version = pytest.mark.parametrize("version", FROZEN_VERSIONS)


def tuning(name):
    return next(s for s in S.tuning_set() if s.name == name)


# ---------------------------------------------------------------- the PI block on toy plants
def first_order(pi, sp, n=600, a=0.95, k=2.0, d=0.0, lo=-10, hi=10, sp_change=None):
    """y+ = a y + (1 - a)(k u + d); returns y history."""
    y, ys = 0.0, []
    for i in range(n):
        s = sp if sp_change is None or i < sp_change[0] else sp_change[1]
        u = pi.step(s, y, 1.0)
        y = a * y + (1 - a) * (k * u + d)
        ys.append(y)
    return np.array(ys)


def test_integral_action_removes_offset():
    pi = PI(Kc=0.3, Ti=10.0, lo=-10, hi=10)
    y = first_order(pi, sp=1.0, d=0.5)                 # constant load disturbance too
    assert abs(y[-1] - 1.0) < 1e-3


def test_reverse_action_sign():
    pi = PI(Kc=0.1, Ti=10.0, lo=0, hi=1, direction=-1.0)
    pi.init(0.5)
    assert pi.step(sp=70.0, y=75.0, dt=1.0) > 0.5     # too hot -> open the cooling valve


def test_antiwindup_recovers_faster_than_naive():
    """Unreachable setpoint for 300 steps, then a reachable one. Without anti-windup the integrator
    winds up and the output stays saturated long after the setpoint drops."""
    def settle_steps(aw):
        pi = PI(Kc=0.3, Ti=10.0, lo=-1, hi=1, antiwindup=aw)
        y = first_order(pi, sp=5.0, n=2000, sp_change=(300, 0.5))[300:]   # k u <= 2 cannot reach 5
        inside = np.abs(y - 0.5) < 0.05
        return next((i for i in range(len(y)) if inside[i:].all()), len(y))
    aw, naive = settle_steps(True), settle_steps(False)
    assert aw < 150 and aw < 0.25 * naive, (aw, naive)


def test_gain_change_is_bumpless():
    pi = PI(Kc=0.2, Ti=20.0, lo=0, hi=1)
    pi.init(0.6, e_now=0.0)
    assert np.isclose(pi.step(70.0, 70.0, 1.0, kmult=1.0), 0.6)
    assert np.isclose(pi.step(70.0, 70.0, 1.0, kmult=3.0), 0.6)   # zero error: new gain, same output


def test_schedule_factor_is_one_at_reference_and_clipped():
    tab = FROZEN["schedules"]["prim"]   # same table in every version (design plant)
    assert np.isclose(schedule_factor(tab, NOMINAL_POS[1]), 1.0, atol=0.05)
    assert 1 / 3 <= schedule_factor(tab, 0.15) <= 3 and 1 / 3 <= schedule_factor(tab, 1.0) <= 3


# ---------------------------------------------------------------- the tuning procedure
@per_version
def test_bump_fits_are_good_and_have_the_right_signs(version):
    fits = load_config(version)["provenance"]["bump_fits"]
    assert fits["rack"]["k"] < 0 and fits["prim"]["k"] < 0 and fits["pump"]["k"] > 0
    assert fits["rack"]["rmse"] < 0.05 and fits["prim"]["rmse"] < 0.2


@per_version
def test_frozen_config_records_a_fixed_budget(version):
    pv = load_config(version)["provenance"]
    assert pv["budget"]["total"] == len(pv["history"]) == 64
    assert pv["best"]["J"] <= pv["simc_candidate"]["J"]


@per_version
def test_frozen_config_reproduces_its_tuning_score(version):
    fz = load_config(version)
    ev = T.evaluate(fz["controller"], fz["schedules"], version)
    assert np.isclose(ev["J"], fz["provenance"]["best"]["J"], rtol=1e-9)
    assert fz["provenance"]["tuning_scenarios"] == [s.name for s in S.tuning_set()]
    from sim.uncertainty import same_plants, tuning_plants
    assert same_plants(fz["provenance"]["robust_tuning"]["plants"], tuning_plants())   # decision D8


# ---------------------------------------------------------------- closed loop on the plant
@per_version
def test_bumpless_start_on_the_plant(version):
    lg = simulate(CDUPID(version=version), tuning("tune_nominal"), noise=False)
    assert np.max(np.abs(lg["cmd"][0] - np.array(NOMINAL_POS))) < 0.05


@per_version
def test_closed_loop_offset_removal(version):
    """Nominal tuning scenario: GPUs settle on the setpoint, supply temperature on its setpoint."""
    c = load_config(version)["controller"]
    lg = simulate(CDUPID(version=version), tuning("tune_nominal"), noise=False)
    tail = slice(-300, None)
    assert abs(lg["T_gpu"][tail].mean() - c["T_gpu_sp"]) < 0.2
    assert abs(lg["T_cdu_sup"][tail].mean() - c["T_sup_sp"]) < 0.2
    assert abs(lg["pos"][tail, 2:].max(axis=1).mean() - c["valve_target"]) < 0.03


@per_version
def test_robust_to_50_percent_longer_delays(version):
    """Pipes holding 50 % more coolant than designed (18 s each way at nominal flow): still stable and under the limit on the spike."""
    lg = simulate(CDUPID(version=version), tuning("tune_spike"), noise=False,
                  plant_overrides={"M_sup": 1.5 * 115.2, "M_ret": 1.5 * 115.2})
    m = compute(lg)
    assert m["Ks_above"] == 0.0
    assert lg["T_gpu"][-300:].std(axis=0).max() < 0.3          # settled, no sustained oscillation


def test_stage_cost_sums_to_episode_cost():
    """MPC and RL use stage_cost; PID tuning uses episode_cost. They must agree."""
    lg = simulate(CDUPID(version=FROZEN_VERSIONS[0]), tuning("tune_spike"), seed=0)
    k0 = 120
    dpos = np.abs(np.diff(lg["pos"], axis=0, prepend=lg["pos"][:1]))
    total = sum(stage_cost(lg["P_pump"][k], lg["P_fw_pump"][k], lg["T_gpu"][k], dpos[k], lg.dt)
                for k in range(k0, len(lg["t"])))
    assert np.isclose(total, episode_cost(compute(lg)), rtol=1e-9)


@per_version
@pytest.mark.parametrize("name", ["tune_spike", "tune_bursts"])
def test_compute_time_is_negligible(name, version):
    lg = simulate(CDUPID(version=version), tuning(name))
    assert np.percentile(lg["compute_s"], 95) < 1e-3          # under 1 ms per step
