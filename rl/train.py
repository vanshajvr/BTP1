"""SAC training for the RL strand (Phase 5).

    python -m rl.train --run pilot_a --seed 0 --steps 150000 [--set action_mode=absolute ...]

Every `eval_every` agent steps the current actor is exported and scored with the SAME robust objective that
selected the PID and MPC settings (decision D8): shared cost summed over the 7 tuning scenarios, averaged over
the nominal plant and the 2 seeded perturbed plants, deterministic policy, noise seed 0. The checkpoint with
the lowest score is the run's result (selection on the tuning set, never on test data).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from analysis.cost import episode_cost
from analysis.metrics import compute
from controllers.rl import MLPPolicy, RLController
from rl.features import EnvConfig
from sim import scenarios as S
from sim.run_sim import simulate
from sim.uncertainty import tuning_plants

ROOT = Path(__file__).resolve().parents[1]

SAC_DEFAULTS = dict(
    learning_rate=3e-4, buffer_size=1_000_000, batch_size=256, gamma=0.99, tau=0.005,
    learning_starts=10_000, train_freq=1, gradient_steps=1, ent_coef="auto", net_arch=[256, 256],
)


def export_actor(model, env_cfg: EnvConfig, meta: dict) -> MLPPolicy:
    """Copy the SB3 actor (latent_pi MLP + mu head) into a NumPy policy."""
    actor = model.policy.actor
    mu, clip = actor.mu, 0.0
    if mu.__class__.__name__ == "Sequential":          # gSDE: Linear followed by Hardtanh(-clip_mean, clip_mean)
        clip = float(mu[1].max_val)
        mu = mu[0]
    lin = [m for m in actor.latent_pi if m.__class__.__name__ == "Linear"] + [mu]
    Ws = [m.weight.detach().cpu().numpy().astype(np.float64) for m in lin]
    bs = [m.bias.detach().cpu().numpy().astype(np.float64) for m in lin]
    return MLPPolicy(Ws, bs, env_cfg.to_dict(), meta, clip_mean=clip)


def evaluate(policy: MLPPolicy) -> dict:
    """Robust tuning objective (D8), identical in form to controllers/pid_tuning.py and mpc_tuning.py."""
    per_plant = []
    for ov in tuning_plants():
        per = {}
        for sc in S.tuning_set():
            m = compute(simulate(RLController(policy), sc, seed=0, plant_overrides=ov))
            per[sc.name] = dict(J=episode_cost(m), peak_T=m["peak_T"], Ks_above=m["Ks_above"],
                                E_kWh=m["E_pump_kWh"] + m["E_fw_pump_kWh"])
        per_plant.append(per)
    J = float(np.mean([sum(v["J"] for v in per.values()) for per in per_plant]))
    Ks = float(np.mean([sum(v["Ks_above"] for v in per.values()) for per in per_plant]))
    return dict(J=J, Ks_above=Ks, per_scenario=per_plant[0], per_plant=per_plant)


def train(run: str, seed: int, steps: int, env_cfg: EnvConfig, sac_kw: dict, eval_every: int = 25_000,
          outroot: Path = ROOT / "results" / "rl") -> dict:
    import torch
    from stable_baselines3 import SAC
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.monitor import Monitor

    from rl.env import CoolingEnv

    torch.set_num_threads(1)
    out = outroot / run / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    kw = {**SAC_DEFAULTS, **sac_kw}
    net = kw.pop("net_arch")
    env = Monitor(CoolingEnv(env_cfg), str(out / "monitor"), info_keywords=())
    env.reset(seed=seed)
    model = SAC("MlpPolicy", env, seed=seed, policy_kwargs=dict(net_arch=net), verbose=0, device="cpu", **kw)
    history, best = [], dict(J=np.inf)
    t_start = time.time()

    class Eval(BaseCallback):
        def _on_step(self):
            n = self.num_timesteps
            if n % eval_every == 0 or n == steps:
                meta = dict(run=run, seed=seed, step=n, sac=kw | dict(net_arch=net))
                pol = export_actor(self.model, env_cfg, meta)
                ev = evaluate(pol)
                rec = dict(step=n, J=ev["J"], Ks_above=ev["Ks_above"], wall_s=time.time() - t_start)
                history.append(rec)
                pol.save(out / f"ckpt_{n}.npz")
                if ev["J"] < best["J"]:
                    best.update(rec, per_scenario=ev["per_scenario"])
                    pol.save(out / "best.npz")
                (out / "history.json").write_text(json.dumps(dict(history=history, best=best), indent=1))
                print(f"[{run} s{seed}] step {n:>7}  J={ev['J']:.3f}  Ks={ev['Ks_above']:.1f}  "
                      f"best={best['J']:.3f}  {time.time() - t_start:.0f}s", flush=True)
            return True

    model.learn(total_timesteps=steps, callback=Eval())
    summary = dict(run=run, seed=seed, steps=steps, env_cfg=env_cfg.to_dict(), sac=kw | dict(net_arch=net),
                   history=history, best=best, wall_s=time.time() - t_start)
    (out / "history.json").write_text(json.dumps(summary, indent=1))
    return summary


def _parse_sets(items):
    env_kw, sac_kw = {}, {}
    fields = EnvConfig().to_dict()
    for it in items or []:
        k, v = it.split("=", 1)
        try:
            v = json.loads(v)
        except json.JSONDecodeError:
            pass
        (env_kw if k in fields else sac_kw)[k] = v
    return EnvConfig(**env_kw), sac_kw


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=150_000)
    ap.add_argument("--eval-every", type=int, default=25_000)
    ap.add_argument("--set", nargs="*", help="EnvConfig or SAC overrides, e.g. action_mode=absolute gamma=0.98")
    a = ap.parse_args()
    cfg, sac_kw = _parse_sets(a.set)
    train(a.run, a.seed, a.steps, cfg, sac_kw, a.eval_every)
