# BTP: PID vs MPC vs RL for AI data-centre liquid cooling

Shared Python plant for the three controller strands: a 4-rack direct-to-chip loop on one CDU. Status: **Phase 1 (plant model) done**. Every parameter is still a placeholder (`docs/parameters.md`).

## Setup
```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                                   # 19 physics checks, about 2 s
python scripts/phase1_step_responses.py     # figures/phase1_step_responses.png
python -m plant.params > docs/parameters.md # regenerate the parameter table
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

## Layout
- `plant/params.py`: every parameter with unit and source
- `plant/hydraulics.py`: pump curve, parallel branches, primary valve, pump power
- `plant/thermal.py`: rack lumps, R(m), epsilon-NTU heat exchanger, chiller proxy
- `plant/model.py`: state layout, rate limits, delays, `Plant`, steady state, linearization
- `tests/test_plant.py`: Phase 1 gate checks
- `docs/model_spec.md`: equations, simplifications, open decisions

## Ground rules
Tune on the tuning scenarios, report on the test scenarios. Controllers use `Plant.measure()` only. No number outside `params.py`. Tag each phase in git (`phase1-plant`, ...).
