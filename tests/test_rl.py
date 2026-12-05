"""Phase 5 (RL) checks: the training environment is the harness, the interface is what it claims, and the
exported policy is the trained one."""
import numpy as np
import pytest

from analysis.cost import stage_cost
from controllers.rl import DEFAULT_MODEL, MLPPolicy, RLController
from plant import NOMINAL_POS
from rl.env import CoolingEnv
from rl.features import N_OBS, OBS_NAMES, TS, AgentCore, EnvConfig
from sim import scenarios as S
from sim.interface import make_context
from sim.run_sim import simulate
from sim.uncertainty import tuning_plants


def random_policy(cfg=None, seed=0, width=32):
    rng = np.random.default_rng(seed)
    Ws = [rng.normal(0, 0.3, (width, N_OBS)), rng.normal(0, 0.3, (width, width)), rng.normal(0, 0.3, (6, width))]
    return MLPPolicy(Ws, [np.zeros(width), np.zeros(width), np.zeros(6)], (cfg or EnvConfig()).to_dict())


@pytest.mark.parametrize("mode", ["incremental", "absolute"])
def test_env_matches_harness_exactly(mode):
    """Same scenario, plant and noise seed: the env and simulate() produce the same run, and the env's return
    is exactly -reward_scale x the shared cost of that run."""
    cfg = EnvConfig(action_mode=mode)
    pol = random_policy(cfg)
    sc = {s.name: s for s in S.tuning_set()}["tune_stuck_valve"]
    ov = tuning_plants()[2]
    log = simulate(RLController(pol), sc, seed=3, plant_overrides=ov)
    env = CoolingEnv(cfg)
    obs, _ = env.reset(options=dict(scenario=sc, plant=ov, noise_seed=3))
    R, n, trunc = 0.0, 0, False
    while not trunc:
        obs, r, term, trunc, _ = env.step(pol(obs))
        assert not term
        R += r
        n += 1
    assert n == sc.n // TS
    assert np.array_equal(env.ep.pl.pos, log["pos"][-1])
    pos = log["pos"]
    prev = np.vstack([NOMINAL_POS, pos[:-1]])
    cost = sum(stage_cost(log["P_pump"][k], log["P_fw_pump"][k], log["T_gpu"][k], pos[k] - prev[k], sc.dt)
               for k in range(sc.n))
    assert R == pytest.approx(-cfg.reward_scale * cost, rel=1e-12)


def test_reward_floor_only_caps_catastrophic_steps():
    sc = {s.name: s for s in S.tuning_set()}["tune_spike"]
    pol = random_policy()
    rewards = {}
    for floor in (0.0, 200.0):
        env = CoolingEnv(EnvConfig(reward_floor=floor))
        obs, _ = env.reset(options=dict(scenario=sc, plant=None, noise_seed=0))
        rs, trunc = [], False
        while not trunc:
            obs, r, _, trunc, info = env.step(pol(obs))
            rs.append(r)
        rewards[floor] = np.array(rs)
    raw, capped = rewards[0.0], rewards[200.0]
    assert np.all(capped >= -200.0)
    assert np.array_equal(capped[raw >= -200.0], raw[raw >= -200.0])
    assert np.any(raw < -200.0)       # the random policy does overshoot, so the cap was exercised


def test_observation_is_finite_and_scaled_near_nominal():
    env = CoolingEnv()
    obs, _ = env.reset(seed=1, options=dict(scenario=S.nominal(), plant=None, noise_seed=0))
    assert obs.shape == (N_OBS,) == (len(OBS_NAMES),)
    assert np.all(np.isfinite(obs)) and obs.dtype == np.float32
    assert np.max(np.abs(obs)) < 2.0          # scaling puts the nominal point near zero


def test_action_mapping():
    ctx = make_context(1.0, 0)
    meas = {"pos": np.array(NOMINAL_POS), "T_gpu": np.zeros(4), "Q_rack": np.zeros(4)}
    core = AgentCore(EnvConfig("incremental"), ctx.cmd_lo, ctx.cmd_hi, ctx.cmd_rate)
    core.reset(meas)
    assert np.allclose(core.command(np.zeros(6)), NOMINAL_POS)                       # a = 0 holds
    up = core.command(np.ones(6))
    assert np.allclose(up, np.minimum(np.array(NOMINAL_POS) + ctx.cmd_rate * TS, ctx.cmd_hi))
    core = AgentCore(EnvConfig("absolute"), ctx.cmd_lo, ctx.cmd_hi, ctx.cmd_rate)
    core.reset(meas)
    assert np.allclose(core.command(-np.ones(6)), ctx.cmd_lo)
    assert np.allclose(core.command(np.ones(6)), ctx.cmd_hi)


def test_controller_holds_command_between_decisions():
    log = simulate(RLController(random_policy()), S.nominal(), seed=0)
    cmd = log["cmd"]
    for k in range(1, 200):
        if k % TS:
            assert np.array_equal(cmd[k], cmd[k - 1])


def test_policy_roundtrip(tmp_path):
    pol = random_policy(EnvConfig(margin_K=1.0, margin_w=5.0))
    pol.save(tmp_path / "p.npz")
    q = MLPPolicy.load(tmp_path / "p.npz")
    x = np.random.default_rng(0).normal(size=N_OBS)
    assert np.array_equal(pol(x), q(x)) and q.env_cfg == pol.env_cfg


@pytest.mark.parametrize("use_sde", [False, True])
def test_export_matches_sb3_actor(use_sde):
    pytest.importorskip("stable_baselines3")
    from stable_baselines3 import SAC

    from rl.train import export_actor
    env = CoolingEnv()
    model = SAC("MlpPolicy", env, seed=0, use_sde=use_sde, policy_kwargs=dict(net_arch=[32, 32]), device="cpu")
    pol = export_actor(model, EnvConfig(), {})
    obs, _ = env.reset(seed=0)
    a, _ = model.predict(obs, deterministic=True)
    assert np.allclose(a, pol(obs), atol=1e-5)


@pytest.mark.skipif(not DEFAULT_MODEL.exists(), reason="no trained model committed yet")
def test_frozen_policy_runs_within_limits():
    ctx = make_context(1.0, 0)
    log = simulate(RLController(), {s.name: s for s in S.test_set()}["test_spike"], seed=0)
    assert np.all(log["cmd"] >= ctx.cmd_lo - 1e-12) and np.all(log["cmd"] <= ctx.cmd_hi + 1e-12)
    assert np.all(np.isfinite(log["T_gpu"]))


@pytest.mark.skipif(not DEFAULT_MODEL.exists(), reason="no trained model committed yet")
def test_frozen_policy_reproduces_its_tuning_score():
    import json
    from pathlib import Path

    from rl.train import evaluate
    cfg = json.loads((Path(__file__).resolve().parents[1] / "configs" / "rl.json").read_text())
    best = min(cfg["seeds"], key=lambda s: s["tuning_J"])
    assert cfg["selected_seed"] == best["seed"]                     # frozen = best seed on the tuning set
    ev = evaluate(MLPPolicy.load(DEFAULT_MODEL))
    assert np.isclose(ev["J"], best["tuning_J"], rtol=1e-6)
