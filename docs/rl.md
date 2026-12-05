# RL (Phase 5): Soft Actor-Critic

Status: **frozen** (`configs/rl.json`, `models/rl_sac.npz`). Code: `rl/features.py` (what the agent sees and
does), `rl/env.py` (Gymnasium environment = the harness), `rl/train.py` (SAC, checkpoint scoring),
`controllers/rl.py` (deployed policy, NumPy), `scripts/phase5_train.py`, `scripts/phase5_report.py`.
Numbers below come from `results/phase5_rl.md`.

## Design

| Part | Choice | Why |
| --- | --- | --- |
| Algorithm | SAC (Haarnoja et al. 2018), stable-baselines3, published default network and optimiser settings (2 x 256 ReLU, Adam 3e-4, batch 256, buffer 1e6, tau 0.005) | Standard off-policy method for continuous actions; defaults avoid a hidden hyperparameter search |
| Timing (D2) | Decide every 5 s, hold the command for 5 plant steps | Same as MPC |
| Observation (42 values) | The sensors every controller gets, averaged over the last 5 s (noise down about sqrt 5): GPU, rack-outlet and loop temperatures, flows, header pressure, measured positions, loads, facility water; plus the change in GPU temperature and load since the last decision and the agent's own last command. Fixed scaling, no running statistics | Same information as PID/MPC; no forecast because the harness forecast is persistence, which repeats the measured load; seeing command and measured position lets the agent notice a stuck valve |
| Action (6 values) | Absolute: each action in [-1, 1] maps linearly to the actuator range; the actuators still apply their rate limits | Incremental actions were tried and drifted (see pilots) |
| Reward | -1000 x the shared stage cost (pumping energy, K s over 85 C, actuator travel) over the 5 s, capped below at -200 per decision | Same objective as PID tuning and the MPC cost. The cap only affects catastrophic steps (more than about 4 K-rack over the limit for a whole decision); without it the random first 10k steps produced penalties of up to 1e5 per step and the critic could not resolve energy differences of about 1 |
| Discount | gamma = 0.98 per decision (about 250 s look-ahead) | GPU thermal time constants are tens of seconds |
| Exploration | SAC's automatic entropy tuning, starting at alpha = 0.1 | alpha = 1.0 (default start) swamped the energy signal early on |
| Training data | A fresh random scenario (`sample_training`: spike, bursts, hot water, pump wear, stuck valve) and a fresh random plant (`sample_plant`, all ASSUMED parameters within +-20 %, D8) every episode, sensor noise on | Never the tuning, test, OOD or held-out cases. Stuck-valve family added in Phase 5 because PID and MPC were tuned on a stuck valve (D7) |
| Selection | Every 10k steps the deterministic policy is scored on the robust tuning objective (7 tuning scenarios x nominal + 2 perturbed plants, the same objective that picked the PID and MPC settings); best checkpoint per seed; best seed is frozen | Selection on tuning data only |
| Seeds | 5 seeds x 300k decisions (about 830 episodes, 420 simulated hours each); all seeds reported on the test set | RL results vary between seeds (Henderson et al. 2018) |
| Deployment | Actor exported to NumPy; action = tanh(mean), no exploration noise | Deterministic, no PyTorch needed to evaluate, microsecond inference |

## Pilot runs (design choices, tuning objective only, 1 seed, 150k steps)

| Pilot | Settings | Best tuning J | Outcome |
| --- | --- | --- | --- |
| pilot_inc | incremental actions, no reward cap, gamma 0.99, alpha start 1.0 | 14.1 | Deterministic policy drifted: tuning score 610 at 75k |
| pilot_abs | absolute actions, otherwise as above | 14.2 | Slow; heavy overshoot and actuator chatter |
| pilot2_sde | absolute, gSDE exploration, gamma 0.98, alpha start 0.1 | 18.9 (stopped at 40k) | Stuck in "cool everything" (no overshoot, 4x the energy) |
| p3_inc | incremental (half step), reward cap 200, gamma 0.98, alpha start 0.1 | 3.54 | Learns, but checkpoints swing widely |
| **p3_abs** | **absolute, reward cap 200, gamma 0.98, alpha start 0.1** | **2.49** | Chosen; final seed 0 reproduces it exactly |

For reference, the same objective scores PID v2 at 2.46 and MPC at 1.13.

## Training (5 seeds, `configs/rl.json`)

Every seed beats the tuned PID v2 on the tuning objective; none reaches the tuned MPC. Seed 1 is frozen.

| Seed | Best tuning J | At step | Test-set J (8 scenarios, noise seed 0) |
| --- | --- | --- | --- |
| 0 | 2.06 | 180k | 2.86 |
| **1 (frozen)** | **1.56** | **200k** | **2.05** |
| 2 | 2.11 | 200k | 2.70 |
| 3 | 2.13 | 300k | 2.60 |
| 4 | 2.09 | 300k | 2.73 |

Reference on the same tuning objective: PID v2 2.46, MPC 1.13. Training cost: about 71 min per seed on one CPU
core (about 6 CPU-hours for all five); evaluation of the frozen policy needs no PyTorch. Learning curves:
`figures/phase5_learning.png`.

## Results (frozen policy, 3 noise seeds; `results/phase5_rl.md`)

| | RL (SAC) | MPC | PID v2 |
| --- | --- | --- | --- |
| Shared cost, 8 test scenarios | 2.05 | 1.34 | 3.30 |
| Every training seed, same 8 scenarios | 2.05 to 2.86 (median 2.70) | | |
| Median pumping per 30 min (test, OOD, held-out) | 0.18 kWh | 0.15 kWh | 0.23 kWh |
| Typical GPU temperature (median of test means) | about 80 C | about 83 C | about 77 C |
| Test stuck valve | 82.9 C, no overshoot | 84.4 C, none | 85.4 C, 1.8 K s |
| OOD hot fast bursts | 85.7 C, 11.6 K s; J 1.02 | 85.3 C, 0.9 K s; J 0.52 | 85.5 C, 3.2 K s; J 2.14 |
| Held-out stuck valve | 81.5 C, none; J 0.22 | 83.8 C, none; J 0.16 | 83.2 C, none; J 0.35 |
| Actuator travel (test) | 10 to 71 units | 2 to 19 units | 41 to 120 units |
| Compute per call | p99 0.19 ms | p99 23 ms | p99 0.06 ms |

## Reading the results

- RL sits between PID and MPC on cost in every scenario (test, OOD, held-out) except the test spike (0.40 against PID v2 0.39). It
  learned no explicit model, only from simulated experience inside the training ranges.
- Its temperatures sit between PID's and MPC's, so its energy comparison with either is less confounded by
  temperature than MPC vs PID; Phase 6 still compares all three at matched temperature.
- Outside the training ranges (OOD) it overshoots most (11.6 K s, peak 85.7 C): the expected weakness of a
  learned policy. Its cost there is still below PID v2's because PID pumps far harder.
- During load spikes the policy chatters (visible in `figures/phase5_rl.png`, test spike): more travel than MPC.
- No safety shield was needed on the test or held-out cases, so none was added.
- Seed spread is reported because a single lucky seed would overstate RL: the worst seed (2.86) still beats PID v2
  (3.30) on the test set.

## Checks (`tests/test_rl.py`)

- Environment and harness give the identical run (positions bit for bit; env return equals -1000 x the shared cost
  of the harness run), both action modes.
- Reward cap changes only steps below the cap.
- Observation finite and near zero at the nominal point; action mapping (hold, rate limits, range ends).
- Command held between decisions; exported NumPy actor equals the SB3 actor (with and without gSDE).
- Frozen policy runs within actuator limits.
