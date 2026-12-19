# exp04: can a steady 25° drift be held at all? (Hannes, no RL)

**Question:** is exp03's failure the simulator or the learning?

**Setup:** R 10 m gravel circle, car started already drifting (β −25°, yaw rate v/R). A: fixed steering and throttle (grid). B/C: simple feedback controller δ = δ₀ + k_β(β − β_target), throttle on speed, at the agent's limits (10 Hz, 1 rad/s) and faster (4 rad/s, 100 Hz). Car values before the paper match.

**Result:** fixed inputs hold the drift at most 3.5 s (unstable open loop). The feedback controller holds β = −20.3° ± 0.4° at 6 m/s for the full 20 s, but only 2 of 81 settings do. So a drift is possible but the region is narrow: exp03's failure is an exploration problem.

**Files:** `figures/physics_check.png`. Run: `python -m experiments.exp04_drift_physics_check.run`.
