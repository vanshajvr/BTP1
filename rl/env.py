"""Gymnasium environment for the RL strand (Phase 5).

The environment IS the evaluation harness: it drives sim.run_sim.Episode, the same stepping core `simulate`
uses, so plant, sensor noise, faults and actuator limits are identical (tests/test_rl.py checks parity).

Each reset draws a fresh training scenario (sim.scenarios.sample_training) and a fresh perturbed plant
(sim.uncertainty.sample_plant, decision D8), so the agent never sees the tuning, test, OOD or held-out cases.

Reward per decision = -reward_scale * (shared stage cost summed over the 5 plant steps)
                      - shaping terms set in EnvConfig (margin and smoothness; both reported),
optionally capped below at -reward_floor so that catastrophic exploration steps (a random policy overshoots
by hundreds of K s) do not dominate the critic's value scale. Selection always uses the uncapped shared cost.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np

from analysis.cost import stage_cost
from rl.features import N_ACT, N_OBS, OBS_CLIP, TS, AgentCore, EnvConfig
from sim.run_sim import Episode
from sim.scenarios import sample_training
from sim.uncertainty import sample_plant


class CoolingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, cfg: EnvConfig | None = None, scenario_fn=None, plant_fn=None, noise: bool = True):
        """scenario_fn(rng) -> Scenario and plant_fn(rng) -> overrides | None; defaults are the training draws."""
        self.cfg = cfg or EnvConfig()
        self.scenario_fn = scenario_fn or sample_training
        self.plant_fn = plant_fn or sample_plant
        self.noise = noise
        self.observation_space = gym.spaces.Box(-OBS_CLIP, OBS_CLIP, (N_OBS,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (N_ACT,), np.float32)
        self.ep = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        rng, o = self.np_random, options or {}
        sc = o["scenario"] if "scenario" in o else self.scenario_fn(rng)
        ov = o["plant"] if "plant" in o else self.plant_fn(rng)
        noise_seed = o["noise_seed"] if "noise_seed" in o else int(rng.integers(2**31))
        self.ep = Episode(sc, seed=noise_seed, plant_overrides=ov, noise=self.noise)
        ctx = self.ep.ctx
        self.core = AgentCore(self.cfg, ctx.cmd_lo, ctx.cmd_hi, ctx.cmd_rate)
        self.core.reset(self.ep.meas)
        self.T_limit = ctx.T_gpu_max
        self.pos = self.ep.pl.pos.copy()        # true positions, for the travel term of the cost only
        return self.core.observation(), {"scenario": sc.name}

    def step(self, action):
        cmd = self.core.command(action)
        cost = shaping = 0.0
        ep, cfg = self.ep, self.cfg
        for _ in range(TS):
            d = ep.step(cmd)
            pos = np.asarray(d["pos"], float)
            cost += stage_cost(d["P_pump"], d["P_fw_pump"], d["T_gpu"], pos - self.pos, ep.sc.dt, self.T_limit)
            if cfg.margin_w > 0:
                ex = np.clip(np.asarray(d["T_gpu"]) - (self.T_limit - cfg.margin_K), 0, None)
                shaping += cfg.margin_w * float(np.sum(ex ** 2)) / TS
            self.pos = pos
            if ep.done:
                break
            self.core.observe(ep.meas)
        shaping += cfg.smooth_w * float(np.sum(self.core.last_move ** 2))
        reward = -cfg.reward_scale * cost - shaping
        if cfg.reward_floor > 0:
            reward = max(reward, -cfg.reward_floor)
        truncated = ep.done
        obs = self.core.observation()
        info = {"cost": cost, "shaping": shaping}
        return obs, float(reward), False, truncated, info
