"""Phase 6 checks: the analysis sweeps change exactly one knob of a frozen controller, and the sensitivity
study perturbs only the named true-plant parameters."""
import importlib.util
from pathlib import Path

import numpy as np

from controllers.mpc import MPC
from controllers.pid import load_config
from plant.params import values

spec = importlib.util.spec_from_file_location("phase6", Path(__file__).resolve().parents[1] / "scripts" / "phase6_report.py")
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)


def test_pid_sweep_changes_only_the_setpoint():
    frozen = load_config("v2")["controller"]
    c = R.make("pid_v2", 80.0)
    assert c.cfg["T_gpu_sp"] == 80.0
    assert {k: v for k, v in c.cfg.items() if k != "T_gpu_sp"} == {k: v for k, v in frozen.items() if k != "T_gpu_sp"}
    assert R.make("pid_v2", None).cfg == frozen


def test_mpc_sweep_changes_only_the_margin():
    frozen = MPC().cfg
    c = R.make("mpc", 5.0)
    assert c.cfg["margin"] == 5.0
    assert {k: v for k, v in c.cfg.items() if k != "margin"} == {k: v for k, v in frozen.items() if k != "margin"}


def test_sweeps_include_neither_frozen_value_twice():
    assert load_config("v2")["controller"]["T_gpu_sp"] not in R.PID_SP_SWEEP
    assert MPC().cfg["margin"] not in R.MPC_MARGIN_SWEEP


def test_sensitivity_parameters_are_assumed_plant_parameters():
    from plant.params import PARAMS
    nom = values()
    for keys in R.SENS.values():
        for k in keys:
            assert k in nom and PARAMS[k].source == "ASSUMED"
    assert all(np.isfinite(nom[k]) for keys in R.SENS.values() for k in keys)


def test_comparison_covers_every_reported_scenario():
    from sim import scenarios as S
    names = {s.name for s in S.test_set() + S.ood_set() + S.heldout_set()}
    assert set(R.ALL_SC) == names
