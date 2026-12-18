# exp07: SAC with Cai et al. 2020's method on Tavernini's hairpin

**Question:** can SAC learn to drift through this hairpin when it follows a reference trajectory, as in Cai et al. 2020?

**Setup:** paper's hairpin. Cai's method adapted (`src/envs/cai.py`): 42-value state of errors against the reference (line, heading, slip, velocities, 10 points ahead), reward v·(0.4 r_line + 0.4 r_heading + 0.2 r_slip), action smoothing, Cai's network sizes. Our changes: brake allowed; by default the speed factor is capped at the target speed plus a speed-error term; episodes end on a spin (|β| > 90°). Target: the easy line (peak slip 30°, slowest ≈ 11 km/h, 11.3 s along its line). 300k steps, seed 0.

**Result:**

| Run (folder) | Reward | Result |
|---|---|---|
| Run 1 (`easy_run1_no_spin_limit/`) | capped speed, no spin limit | finishes from 50k on, final 11.7 s, but with a 360° pirouette at the apex at ≈ 12 km/h |
| **Run 2 (`easy/`)** | capped speed, spin limit | **clean drift: finishes from 50k on, final 10.35 s, slip 22–34° through the corner, line error 0.26 m, heading error 2.6°, no spin** |
| Speed run (`easy_cai_speed/`) | Cai's uncapped speed factor, spin limit | in progress; at 75k: drifts like the target but barely brakes (47 instead of 15 km/h at s = 40), off at s ≈ 45 m |

Run 2 is the first time an agent drives a drift through the hairpin on the line. It carries 17–18 km/h through the apex instead of the target's 11–13 km/h, which is where it beats the target's time. One seed so far; the 3-seed proof experiment is still open.

**Files (per run folder):** `figures/training_seed0.png`, `figures/sac_internals_seed0.png`, `figures/eval_seed0.png` (every checkpoint vs. target), `gifs/run_seed0.gif` (final model) and checkpoint GIFs. Run: `python -m experiments.exp07_cai_reference.train [--speed-reward cai]`, then `evaluate`; 3 seeds with the stop rule: `train_seeds`.
