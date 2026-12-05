# Held-out scenario log (decision D7)

The held-out scenario was created and locked (fingerprint checked by tests/test_sim.py) on 2026-12-05, in the commit before PID v2 was tuned. Every run of it is appended below by `scripts/phase3_report.py`. Before the first entry, no controller had been run on it.

- 2026-12-05T12:24:21: `heldout_stuck_valve_bursts` run with pid_v1, pid_v2, open_loop_lean, open_loop_nominal, max_cooling (seeds (0, 1, 2)), fingerprint 613a0f1168f740c5...
- 2026-12-05T15:54:01: `heldout_stuck_valve_bursts` run with mpc, pid_v2, open_loop_lean, open_loop_nominal (seeds (0, 1, 2)) for the Phase 4 report (MPC frozen; no tuning follows)
- 2026-12-05T20:52:39: `heldout_stuck_valve_bursts` run with rl_sac, mpc, pid_v2, open_loop_lean (seeds (0, 1, 2)) for the Phase 5 report (RL frozen; no training follows)
- 2026-12-06T02:07:53: `heldout_stuck_valve_bursts` run with pid_v1, pid_v2, mpc, rl_sac, open_loop_lean (seeds (0, 1, 2)) for the Phase 6 comparison (all controllers frozen)
