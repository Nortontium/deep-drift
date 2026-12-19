# exp09: progress reward only (preview of the plan's main agent)

**Status: closed.** A short preview, not the final run.

**Question:** what does the plan's main agent (`docs/CONTEXT.md`, step 3) do after 300k steps? Rewarded only for progress, does it drift on its own?

**Setup:** Tavernini's car model (gravel, RWD, 55 km/h rolling start), from scratch, seed 0, 300k steps. `src/envs/speed_only.py`:
- **Reward:** metres gained along the centre line per step, −50 and episode end for leaving the road. No reference line, no slip, drift or finish term.
- **Observation (33):** speed, slip angle, yaw rate, wheel speeds, steering angle, last action, offset and heading on the road, distances to both edges and to the finish, 10 centre-line points ahead (every 3 m).
- SAC with the plan's starting hyperparameters (256×256, batch 256, γ = 0.98, automatic entropy). No action smoothing, no spin limit. The episode ends at the finish whether the car is straight or not (the paper's straight-finish rule only labels it).
- The paper's line and curves appear in the figures and GIFs for comparison only.

**Result: the drift emerges from progress alone, with counter-steering, and gets more pronounced as the agent gets faster. Best time to the line 10.97 s (paper 9.215 s), but it crosses the line sideways.**

| Checkpoint | Outcome | Time to the line | Peak slip | Steps drifting (\|β\| > 15°) | of those counter-steering | Speed at the line |
|---|---|---|---|---|---|---|
| 25k | stops before the corner, time up | – | 8° | 0 % | – | 0 |
| 50k | creeps to s = 32 m, time up | – | 21° | 1 % | – | 0 |
| 75k | off at s = 67 m | – | spin | 35 % | 43 % | – |
| 100k | slides through the corner, stalls on the exit (s = 83 m) | – | 47° | 22 % | 76 % | – |
| 125k | **first clean finish** | 15.57 s | 50° | 40 % | 100 % | 17 km/h |
| 175k | sideways at the line | 12.53 s | 45° | 48 % | 90 % | 31 km/h |
| 200k | sideways | 11.88 s | 44° | 52 % | 90 % | 34 km/h |
| 225k | sideways | 11.88 s | 32° | 50 % | 61 % | 34 km/h |
| 250k | sideways | 14.09 s | 38° | 37 % | 81 % | 27 km/h |
| **300k** | sideways | **10.97 s** | 44° | **55 %** | **98 %** | 34 km/h |

- **The fixed −50 penalty first teaches it to stop.** Up to ≈ 50k steps the agent brakes to a standstill before the corner and waits for the 40 s limit (crash ≈ 40 m − 50 = −10, stopping ≈ +28). Fuchs et al. 2021 report exactly this for fixed wall penalties and use a penalty ∝ v² instead. Here the agent crept out of the trap by itself: median distance 28 → 38 → 49 m per ≈ 20k steps, the first run to reach the line at ≈ 75k, the first clean finish at 125k.
- **Drift and counter-steer emerge.** From 125k on the car slides through the hairpin at 40–50° and holds 10–20° of opposite lock from s ≈ 30 to 55 m, like the paper's RWD driver (12–18°). At 200k the slip at s = 30/50/60 m is within 2° of the paper's; at the apex it is shallower (37° vs. 54°). It snaps into the counter-steer at turn-in (−29° at s = 30 m) where the paper eases in.
- **Faster goes with more drift** (except one dip at 225–250k): 12.5 s at 48 % of steps drifting → 10.97 s at 55 %. This is the plan's success criterion ("times fall while slip rises"), shown here on one seed.
- **Sideways at the line:** with progress-only reward nothing pays for straightening up, so from ≈ 150k almost every run crosses the line at an angle (96–99.5 % in training). Training times of the few straight finishes: best 11.2 s.
- **Where the time goes:** it leaves the drift earlier than the paper (straight by s ≈ 70 m, the paper slides to ≈ 75 m) and is slow on the exit straight (28 instead of 39 km/h at s = 80 m at 200k). It carries more speed through the apex (18 vs. 14 km/h).

**For the final agent:** use Fuchs' speed-scaled edge penalty (c_w·v²) instead of the fixed −50, which removes the "stand still" trap and the ≈ 100k steps lost to it; decide whether a straight finish should pay; run 3 seeds.

**Files:** `figures/training_seed0.png`, `figures/sac_internals_seed0.png`, `figures/eval_seed0.png` (every checkpoint vs. Fig. 9), `gifs/run_seed0.gif` (final), `gifs/progress_200k.gif` (paper-like drift). Kept locally only (40 s episodes, large): `progress_25k.gif` (stops before the corner), `progress_100k.gif` (first slide through the corner).

**Run:** `python -m experiments.exp09_speed_only.train`, then `python -m experiments.exp09_speed_only.evaluate`.
