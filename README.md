# BTP: PID vs MPC vs RL for AI data-centre liquid cooling

Shared Python plant for the three controller strands: a 4-rack direct-to-chip loop on one CDU. Status: **Phase 1 (plant) and Phase 2 (harness, scenarios, metrics) done**; next is Phase 3 (PID). Every parameter is still a placeholder (`docs/parameters.md`).

## Setup
```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
make test      # 46 checks (plant physics + harness, metrics, scenario split), about 6 s
make phase1    # figures/phase1_step_responses.png
make phase2    # open-loop references on test + OOD: results/, figures/, docs/scenarios.md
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
Report `S.test_set()` and `S.ood_set()` only. RL trains on `S.sample_training(rng)`, which stays inside `S.RANDOMIZATION`; the OOD case is outside it (tested).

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
- `tests/test_plant.py`, `tests/test_sim.py`: Phase 1 and Phase 2 gate checks
- `docs/model_spec.md`: equations, simplifications, open decisions

## Ground rules
Tune on the tuning scenarios, report on the test scenarios. Controllers use `Plant.measure()` only. No number outside `params.py`. Tag each phase in git (`phase1-plant`, ...).
