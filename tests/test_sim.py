"""Phase 2 gate: metrics on synthetic signals, reproducibility, scenario split, harness rules."""
import numpy as np
import pytest

from analysis.metrics import compute, rainflow, turning_points
from controllers.baselines import Constant, LeanConstant, MaxCooling
from plant import NOMINAL_POS, SENSORS
from sim.interface import Controller
from sim.run_sim import RunLog, make_forecast, simulate
from sim import scenarios as S
from sim.scenarios import RANDOMIZATION, all_fixed, ood_set, sample_training, tuning_set  # not test_set: pytest would collect it



# ---------------------------------------------------------------- metrics on synthetic signals
def fake_log(T, P_pump=None, pos=None, dt=1.0):
    n = len(T)
    T = np.asarray(T, float).reshape(n, -1)
    d = dict(T_gpu=T, P_pump=np.zeros(n) if P_pump is None else P_pump, P_fw_pump=np.zeros(n),
             P_chiller=np.zeros(n), pos=np.zeros((n, 6)) if pos is None else pos, compute_s=np.full(n, 1e-3))
    return RunLog("fake", "synthetic", "test", 0, "none", dt, d)


def test_rainflow_astm_e1049_example():
    # ASTM E1049-85, Fig. 6 example: ranges 3 (0.5), 4 (1.5), 6 (0.5), 8 (1.0), 9 (0.5)
    cyc = rainflow(np.array([-2, 1, -3, 5, -1, 3, -4, 4, -2], float))
    tally = {}
    for r, c in cyc:
        tally[r] = tally.get(r, 0) + c
    assert tally == {3.0: 0.5, 4.0: 1.5, 6.0: 0.5, 8.0: 1.0, 9.0: 0.5}


def test_rainflow_sine_counts_full_cycles():
    t = np.arange(0, 1000, 0.5)
    x = 60 + 3 * np.sin(2 * np.pi * t / 100)            # 10 periods, range 6 K
    cyc = rainflow(x)
    total = sum(c for r, c in cyc if r > 5.9)
    assert 9.5 <= total <= 10.5


def test_turning_points_collapse_plateaus():
    assert np.array_equal(turning_points(np.array([1, 1, 2, 2, 2, 1, 1, 3])), [1, 2, 1, 3])


def test_peak_time_above_and_overshoot_integral():
    T = np.full(400, 80.0)
    T[200:250] = 87.0                                   # 50 s at 2 K over an 85 C limit
    m = compute(fake_log(T), T_limit=85.0, warmup_s=0)
    assert m["peak_T"] == 87.0
    assert m["rack_s_above"] == 50.0
    assert np.isclose(m["Ks_above"], 100.0)


def test_warmup_excluded():
    T = np.full(400, 70.0)
    T[:100] = 99.0
    assert compute(fake_log(T), warmup_s=120)["peak_T"] == 70.0


def test_energy_integration():
    m = compute(fake_log(np.full(3600, 60.0), P_pump=np.full(3600, 2.0)), warmup_s=0)
    assert np.isclose(m["E_pump_kWh"], 2.0)             # 2 kW for 1 h


def test_actuator_travel():
    pos = np.zeros((5, 6))
    pos[:, 0] = [0.5, 0.6, 0.4, 0.4, 0.5]               # |0.1| + |0.2| + 0 + |0.1|
    m = compute(fake_log(np.full(5, 60.0), pos=pos), warmup_s=0)
    assert np.isclose(m["travel_pump"], 0.4)


# ---------------------------------------------------------------- scenarios and split
def test_scenarios_reproducible_by_seed():
    for a, b in zip(all_fixed(), all_fixed()):
        assert np.array_equal(a.Q, b.Q) and np.array_equal(a.T_fw, b.T_fw)


def test_split_names_disjoint_and_parameters_differ():
    tune, test, ood = tuning_set(), S.test_set(), ood_set()
    names = [s.name for s in tune + test + ood]
    assert len(names) == len(set(names))
    tune_meta = [s.meta for s in tune]
    assert all(s.meta not in tune_meta for s in test + ood)
    assert {s.seed for s in tune}.isdisjoint({s.seed for s in test + ood})


def _outside(meta):
    return [k for k, (lo, hi) in RANDOMIZATION.items() if k in meta and not lo <= meta[k] <= hi]


def test_test_set_is_in_distribution():
    for s in S.test_set():
        assert _outside(s.meta) == [], (s.name, _outside(s.meta))


def test_ood_is_outside_training_ranges_on_several_axes():
    for s in ood_set():
        assert len(_outside(s.meta)) >= 3, (s.name, _outside(s.meta))


def test_training_samples_stay_inside_ranges():
    rng = np.random.default_rng(0)
    for _ in range(200):
        s = sample_training(rng)
        assert _outside(s.meta) == [], (s.name, _outside(s.meta))
        assert s.split == "train"


# ---------------------------------------------------------------- harness rules
class Spy(Controller):
    name = "spy"

    def reset(self, meas, ctx):
        super().reset(meas, ctx)
        self.keys, self.ctx_fields = set(meas), set(vars(ctx))

    def act(self, meas, forecast):
        assert set(meas) == set(SENSORS)
        return np.array(NOMINAL_POS)


def test_controller_sees_only_sensors_and_public_context():
    spy = Spy()
    simulate(spy, S.test_set()[0])
    assert spy.keys == set(SENSORS)
    assert spy.ctx_fields == {"dt", "cmd_names", "cmd_lo", "cmd_hi", "cmd_rate", "T_gpu_max", "horizon"}


def test_same_seed_same_run_different_seed_different_noise():
    sc = S.test_set()[0]
    a, b, c = (simulate(Constant(), sc, seed=s) for s in (0, 0, 1))
    assert np.array_equal(a["T_gpu_meas"], b["T_gpu_meas"])
    assert not np.array_equal(a["T_gpu_meas"], c["T_gpu_meas"])
    assert np.array_equal(a["T_gpu"], c["T_gpu"])       # open loop: noise cannot change the plant


def test_perfect_forecast_matches_future_and_persistence_repeats_now():
    sc = S.test_set()[1]
    meas = {"Q_rack": sc.Q[10], "T_fw": sc.T_fw[10]}
    f = make_forecast("perfect", sc, 10, 5, meas)
    assert np.array_equal(f[:, :4], sc.Q[10:15])
    p = make_forecast("persistence", sc, 10, 5, meas)
    assert np.allclose(p, np.append(sc.Q[10], sc.T_fw[10]))


def test_pump_degradation_cuts_flow_after_fault():
    sc = next(s for s in S.test_set() if s.name == "test_pump")
    lg = simulate(Constant(), sc, noise=False)
    t_fault = sc.events[0].t
    before, after = lg["m_total"][int(t_fault) - 5], lg["m_total"][-1]
    assert after < 0.97 * before


def test_stuck_valve_ignores_commands():
    class Wiggle(Controller):
        """Square-wave the rack valve commands between 0.4 and 0.9 every 60 s."""
        name = "wiggle"

        def reset(self, meas, ctx):
            super().reset(meas, ctx)
            self.k = 0

        def act(self, meas, forecast):
            c = np.array(NOMINAL_POS)
            c[2:] = 0.4 if (self.k // 60) % 2 else 0.9
            self.k += 1
            return c

    sc = next(s for s in S.test_set() if s.name == "test_stuck_valve")
    lg = simulate(Wiggle(), sc, noise=False)
    idx, k = sc.events[0].index, int(sc.events[0].t)
    assert np.ptp(lg["pos"][k + 1:, idx]) == 0.0
    assert np.ptp(lg["pos"][k + 1:, idx + 1]) > 0.0     # its neighbour still moves


@pytest.mark.parametrize("sc", S.test_set() + ood_set(), ids=lambda s: s.name)
def test_every_reported_scenario_is_feasible(sc):
    """Full cooling keeps every rack under the limit: no scenario is unwinnable by design."""
    m = compute(simulate(MaxCooling(), sc, noise=False))
    assert m["peak_T"] < 85.0 - 5.0, m["peak_T"]


def test_lean_open_loop_violates_where_control_matters():
    """Running lean without feedback breaks the limit on spikes: the comparison is not trivial."""
    sc = next(s for s in S.test_set() if s.name == "test_spike")
    assert compute(simulate(LeanConstant(), sc, noise=False))["rack_s_above"] > 0


# ---------------------------------------------------------------- held-out lock (decision D7)
HELDOUT_SHA256 = {"heldout_stuck_valve_bursts": "613a0f1168f740c5783c92f60b0f80048165fa706dd33eb70b1fce5c0b5b4bd4"}


def test_heldout_scenario_is_unchanged_since_it_was_locked():
    from sim.scenarios import heldout_set, scenario_fingerprint
    assert {s.name: scenario_fingerprint(s) for s in heldout_set()} == HELDOUT_SHA256


def test_heldout_cannot_be_run_by_accident():
    from sim.scenarios import heldout_set
    with pytest.raises(PermissionError):
        simulate(Constant(), heldout_set()[0])


def test_heldout_differs_from_every_other_scenario():
    from sim.scenarios import heldout_set
    others = all_fixed()
    for h in heldout_set():
        assert h.seed not in {s.seed for s in others}
        assert h.meta not in [s.meta for s in others]


# ---------------------------------------------------------------- robust tuning plants (decision D8)
def test_perturbed_plants_stay_within_20_percent_of_nominal():
    from plant import values
    from sim.uncertainty import PERTURB, UNCERTAIN, sample_plant
    p, rng = values(), np.random.default_rng(1)
    for _ in range(200):
        ov = sample_plant(rng)
        assert set(ov) == set(UNCERTAIN)
        for k, v in ov.items():
            assert (1 - PERTURB) * p[k] - 1e-12 <= v <= (1 + PERTURB) * p[k] + 1e-12


def test_cited_values_and_structure_are_never_perturbed():
    from sim.uncertainty import UNCERTAIN
    from plant.params import PARAMS
    assert all(PARAMS[k].source == "ASSUMED" for k in UNCERTAIN)
    assert {"cp", "rho", "rangeability", "r_exp", "n_cells"}.isdisjoint(UNCERTAIN)


def test_tuning_plants_are_fixed_and_start_with_the_nominal_plant():
    from sim.uncertainty import tuning_plants
    a, b = tuning_plants(), tuning_plants()
    assert a == b and a[0] is None and len(a) == 3
