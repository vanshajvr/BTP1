"""RL controller (Phase 5): a trained SAC policy, run through the same harness as PID and MPC.

The trained actor is exported to a small .npz (weights plus the EnvConfig it was trained with) and evaluated
here in NumPy, so evaluation needs no PyTorch and is deterministic: the action is the mean of the policy,
tanh(mu(obs)), with no exploration noise.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from rl.features import TS, AgentCore, EnvConfig
from sim.interface import Controller

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models" / "rl_sac.npz"


class MLPPolicy:
    """ReLU MLP with a tanh-squashed mean head, as in stable-baselines3's SAC actor."""

    def __init__(self, Ws, bs, env_cfg: dict, meta: dict | None = None, clip_mean: float = 0.0):
        """clip_mean > 0: the pre-tanh mean is clipped to +-clip_mean (SB3 does this when gSDE is on)."""
        self.Ws, self.bs = [np.asarray(w, np.float64) for w in Ws], [np.asarray(b, np.float64) for b in bs]
        self.env_cfg = EnvConfig(**env_cfg)
        self.meta = meta or {}
        self.clip_mean = float(clip_mean)

    def __call__(self, obs):
        h = np.asarray(obs, np.float64)
        for W, b in zip(self.Ws[:-1], self.bs[:-1]):
            h = np.maximum(W @ h + b, 0.0)
        mu = self.Ws[-1] @ h + self.bs[-1]
        if self.clip_mean > 0:
            mu = np.clip(mu, -self.clip_mean, self.clip_mean)
        return np.tanh(mu)

    def save(self, path):
        arrs = {f"W{i}": W for i, W in enumerate(self.Ws)} | {f"b{i}": b for i, b in enumerate(self.bs)}
        np.savez_compressed(path, **arrs, env_cfg=json.dumps(self.env_cfg.to_dict()), meta=json.dumps(self.meta),
                            clip_mean=self.clip_mean)

    @classmethod
    def load(cls, path):
        z = np.load(path)
        n = sum(1 for k in z.files if k.startswith("W"))
        return cls([z[f"W{i}"] for i in range(n)], [z[f"b{i}"] for i in range(n)],
                   json.loads(str(z["env_cfg"])), json.loads(str(z["meta"])),
                   float(z["clip_mean"]) if "clip_mean" in z.files else 0.0)


class RLController(Controller):
    name = "rl_sac"

    def __init__(self, policy: MLPPolicy | str | Path | None = None, name: str | None = None):
        if policy is None or isinstance(policy, (str, Path)):
            policy = MLPPolicy.load(policy or DEFAULT_MODEL)
        self.policy = policy
        if name:
            self.name = name

    def reset(self, meas, ctx):
        super().reset(meas, ctx)
        self.core = AgentCore(self.policy.env_cfg, ctx.cmd_lo, ctx.cmd_hi, ctx.cmd_rate)
        self.core.reset(meas)
        self.k = 0
        self.cmd = self.core.cmd.copy()

    def act(self, meas, forecast):
        if self.k > 0:                          # reset() already took the first reading
            self.core.observe(meas)
        if self.k % TS == 0:
            self.cmd = self.core.command(self.policy(self.core.observation()))
        self.k += 1
        return self.cmd.copy()
