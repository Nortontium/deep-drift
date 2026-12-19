# exp03: can SAC learn to hold a 25° drift on a circle? (Hannes)

**Question:** plan step 2: does the simulator allow a controlled drift that SAC can learn?

**Setup:** R 10 m gravel circle, RWD, 8 m/s rolling start. Reward for slip close to −25°: exp(−((β − β_target)/10°)²). v1 (`../exp03_drift_feasibility_v1_standstill/`): reward alone; v2 (this folder): reward × min(v/8, 1), episode ends below 2 m/s, crash −50. Run with the car values before the paper match (brake split 0.76, axle inertia 1.7).

**Result:**
- **v1 (100k steps):** reward hack. SAC brakes to 0 m/s and holds the steering at ≈ 23°: at standstill β only depends on the steering, so β sits at −31° with no risk.
- **v2 (300k steps):** no drift. Best phase ≈ 150–175k (up to 17 s on track), then back to ≈ 10 s. The car rotates continuously (2–5 full spins per episode) while sliding along the circle at 4–6 m/s. SAC internals were healthy: a local optimum, not a broken training.

**Files:** `figures/training_seed0.png`, `figures/sac_internals_seed0.png`, `figures/eval_seed0.png`.
