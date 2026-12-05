"""Phase 5 training: SAC on the shared harness, N_SEEDS seeds, fixed budget, selection on the tuning set.

    python scripts/phase5_train.py            # trains every seed (2 in parallel), then freezes the result
    python scripts/phase5_train.py --freeze   # only (re)write configs/rl.json and models/ from finished runs

Protocol (decided before training; see docs/rl.md):
- the same EnvConfig and SAC hyperparameters for every seed (chosen in pilot runs on the tuning objective),
- every seed trains for STEPS decisions; its actor is scored every EVAL_EVERY steps on the robust tuning
  objective (D8) and the best checkpoint is that seed's result,
- the frozen controller is the seed with the lowest tuning score; all seeds are reported on the test set.
"""
from pathlib import Path
import argparse
import datetime as dt
import json
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RUN = "final"
N_SEEDS = 5
STEPS = 300_000
EVAL_EVERY = 10_000
PARALLEL = 2
SETTINGS = ["action_mode=absolute", "reward_floor=200", "gamma=0.98", "ent_coef=auto_0.1"]
REFERENCE_TUNING_J = None     # filled from configs/pid_v2.json and configs/mpc.json


def train_all():
    procs, logs = [], ROOT / "results" / "rl" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    pending = list(range(N_SEEDS))
    while pending or procs:
        while pending and len(procs) < PARALLEL:
            s = pending.pop(0)
            cmd = [sys.executable, "-m", "rl.train", "--run", RUN, "--seed", str(s), "--steps", str(STEPS),
                   "--eval-every", str(EVAL_EVERY), "--set", *SETTINGS]
            procs.append(subprocess.Popen(cmd, cwd=ROOT, stdout=open(logs / f"{RUN}_seed{s}.log", "w"),
                                          stderr=subprocess.STDOUT))
        procs[0].wait()
        procs = [p for p in procs if p.poll() is None]


def freeze():
    ref = {v: json.loads((ROOT / "configs" / f"{v}.json").read_text())["provenance"]["best"]["J"]
           for v in ("pid_v2", "mpc")}
    seeds = []
    for s in range(N_SEEDS):
        d = ROOT / "results" / "rl" / RUN / f"seed{s}"
        h = json.loads((d / "history.json").read_text())
        models = ROOT / "models"
        models.mkdir(exist_ok=True)
        shutil.copy(d / "best.npz", models / f"rl_sac_seed{s}.npz")
        hist = ROOT / "models" / f"rl_sac_seed{s}_history.json"
        hist.write_text(json.dumps(dict(history=h["history"], best={k: v for k, v in h["best"].items()
                                                                       if k != "per_scenario"}), indent=1))
        seeds.append(dict(seed=s, tuning_J=h["best"]["J"], step=h["best"]["step"], wall_s=h.get("wall_s"),
                          model=f"models/rl_sac_seed{s}.npz", history=str(hist.relative_to(ROOT)),
                          per_scenario=h["best"]["per_scenario"]))
    best = min(seeds, key=lambda r: r["tuning_J"])
    shutil.copy(ROOT / best["model"], ROOT / "models" / "rl_sac.npz")
    h0 = json.loads((ROOT / "results" / "rl" / RUN / "seed0" / "history.json").read_text())
    cfg = dict(
        frozen=dt.date.today().isoformat(),
        note="Trained on sim.scenarios.sample_training only; selected on the tuning set. Re-run "
             "scripts/phase5_train.py to reproduce; never retrain after looking at test results.",
        env_cfg=h0["env_cfg"], sac=h0["sac"], steps_per_seed=STEPS, eval_every=EVAL_EVERY, n_seeds=N_SEEDS,
        selected_seed=best["seed"], selected_model="models/rl_sac.npz",
        reference_tuning_J=ref, seeds=seeds,
        provenance=dict(
            algorithm="SAC (Haarnoja et al. 2018), stable-baselines3, default network and optimiser settings",
            training_data="sim.scenarios.sample_training (5 families incl. stuck valve) x sim.uncertainty."
                          "sample_plant (+-20 %), sensor noise on; never tuning/test/OOD/held-out cases",
            selection="best checkpoint per seed on the robust tuning objective (D8), then best seed",
            cost_weights=dict(energy=1.0, overshoot=0.01, travel=0.002),
        ),
    )
    (ROOT / "configs" / "rl.json").write_text(json.dumps(cfg, indent=1))
    print(f"frozen seed {best['seed']} (tuning J {best['tuning_J']:.3f}); PID v2 {ref['pid_v2']:.3f}, "
          f"MPC {ref['mpc']:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true")
    a = ap.parse_args()
    if not a.freeze:
        train_all()
    freeze()
