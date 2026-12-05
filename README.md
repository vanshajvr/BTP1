# BTP: PID vs MPC vs RL for AI data-centre liquid cooling

Shared Python plant for the three controller strands: a 4-rack direct-to-chip loop on one CDU. Status: **Phases 1-6 done** (plant; harness, scenarios, metrics; frozen PID v1 and v2; frozen MPC; frozen RL/SAC; comparison, matched-temperature energy, sensitivity, failure analysis in `docs/comparison.md`). Next: Phase 7 (paper and viva). Agreed decisions D1-D8: `docs/model_spec.md`. Every parameter is still a placeholder (`docs/parameters.md`).

## Setup
Use **Python 3.11 to 3.13** (3.15 has no prebuilt wheels yet for the MPC solvers osqp/qdldl).
```
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # enough to run and evaluate everything, including the trained RL policy
pip install -r requirements-rl.txt       # only to RE-TRAIN the RL agent (PyTorch, stable-baselines3)
make test      # all gate checks (plant, harness, PID, MPC, RL), about a minute
make phase1    # figures/phase1_step_responses.png
make phase2    # open-loop references on test + OOD: results/, figures/, docs/scenarios.md
make tune-pid  # re-run PID v1 and v2 tuning (tuning set only, ~3 min); rewrites configs/pid_v1.json, pid_v2.json
make phase3    # frozen PIDs on test, OOD and the locked held-out case: results/phase3_pid.md, figures/phase3_pid.png
make tune-mpc  # re-run the MPC tuning (tuning set only, ~20 min on 2 cores); rewrites configs/mpc.json
make phase4    # frozen MPC vs PID v2, forecast value, horizon sweep: results/phase4_mpc.md, figures/phase4_mpc.png
make train-rl  # re-train SAC: 5 seeds x 300k decisions, ~5 h on 2 cores; rewrites configs/rl.json and models/
make phase5    # frozen RL vs MPC vs PID v2, every seed, learning curves: results/phase5_rl.md, figures/phase5_*.png
make phase6    # final comparison, matched-temperature fronts, +-20 % sensitivity, failure figure (~17 min on 2 cores)
make results   # every reported table and figure, Phases 1-6 (about 30 min); held-out runs are logged
make params    # regenerate docs/parameters.md
```

## Use
```python
from plant import Plant, NOMINAL_POS, NOMINAL_Q, NOMINAL_TFW
pl = Plant()                                     # dt = 1 s
m = pl.reset(NOMINAL_POS, NOMINAL_Q, NOMINAL_TFW) # start at equilibrium
cmd = [0.7, 0.82, 0.7, 0.7, 0.7, 0.7]             # pump, primary valve, rack valves 1-4
m = pl.step(cmd, Q=[160, 100, 100, 100], T_fw=30) # returns sensor values only
pl.diagnostics()                                  # all signals incl. power: metrics/plots only
```
For MPC: `plant.model.advance` is the pure one-step map and `plant.model.linearize` returns A, B, E about any point.

### Writing a controller (all three strands)
```python
from sim.interface import Controller
from sim.run_sim import simulate
from sim import scenarios as S
from analysis.metrics import compute

class MyPID(Controller):
    name = "pid"
    def reset(self, meas, ctx):      # ctx: dt, actuator ranges and rate limits, T_gpu_max, horizon
        super().reset(meas, ctx)
    def act(self, meas, forecast):   # meas: noisy sensors only; forecast: (horizon, 5) or None
        return [0.7, 0.82, 0.7, 0.7, 0.7, 0.7]

for sc in S.tuning_set():            # tune here only
    print(compute(simulate(MyPID(), sc, seed=0, forecast="persistence")))
```
Report `S.test_set()` and `S.ood_set()` only. `S.heldout_set()` is locked: `simulate` refuses it unless `allow_heldout=True` (final evaluations only, logged in `docs/heldout_log.md`). RL trains on `S.sample_training(rng)`, which stays inside `S.RANDOMIZATION`; the OOD case is outside it (tested). `sim.run_sim.Episode` is the stepping core shared by `simulate` and the RL environment.

## Layout
- `plant/params.py`: every parameter with unit and source
- `plant/hydraulics.py`: pump curve, parallel branches, primary valve, pump power
- `plant/thermal.py`: rack lumps, R(m), epsilon-NTU heat exchanger, chiller proxy
- `plant/model.py`: state layout, rate limits, delays, `Plant`, steady state, linearization
- `sim/interface.py`: the controller contract (what a controller may see)
- `sim/scenarios.py`: scenarios, tuning / test / OOD split, RL training ranges
- `sim/run_sim.py`: closed-loop harness (sensor noise, forecasts, faults, logging)
- `analysis/metrics.py`: peak and overshoot, time above limit, rainflow thermal cycles, energy, actuator travel, compute time
- `controllers/baselines.py`: open-loop references (nominal, lean, max cooling)
- `controllers/pid.py`, `controllers/pid_tuning.py`, `configs/pid_v1.json`, `configs/pid_v2.json`: PID baseline v1 and v2, tuning procedure, frozen configs (see `docs/pid.md`)
- `controllers/mpc.py`, `controllers/mpc_tuning.py`, `configs/mpc.json`: MPC (observer, successive linearisation, QP every 5 s; see `docs/mpc.md`)
- `rl/features.py`, `rl/env.py`, `rl/train.py`, `controllers/rl.py`, `configs/rl.json`, `models/`: RL (SAC) observation and action mapping, Gymnasium environment built on the harness, training and checkpoint selection, deployed NumPy policy, frozen result (see `docs/rl.md`)
- `analysis/cost.py`: the one cost shared by PID tuning, the MPC objective and the RL reward
- `tests/test_plant.py`, `tests/test_sim.py`, `tests/test_pid.py`, `tests/test_mpc.py`, `tests/test_rl.py`: Phase 1-5 gate checks
- `docs/model_spec.md`: equations, simplifications, open decisions

## Ground rules
Tune on the tuning scenarios, report on the test scenarios. Controllers use `Plant.measure()` only. No number outside `params.py`. Tag each phase in git (`phase1-plant`, ...).
