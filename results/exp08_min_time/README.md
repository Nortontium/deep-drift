# exp08: follow Tavernini's optimal line as fast as possible

**Question:** with a reward that pays for time instead of matching the target speed, does SAC reach the paper's 9.215 s on the paper's line, or beat it?

**Why:** exp07 proved SAC can drive the drift (best 9.73 s on Tavernini's model) but could not get faster than its target: the capped reward never pays for beating it, and the finish rule carried no reward.

**Setup:** Tavernini's own car model (`src/envs/tavernini/`), gravel, RWD, 55 km/h rolling start, the paper's road-edge rule. Cai's state, action smoothing and networks as in exp07; spin limit 90°. Changes (`experiments/exp08_min_time/config.py`):
- **Reward:** metres gained along the road per step × (0.4 r_line + 0.4 r_heading + 0.2 r_slip) (`progress_reward` in `src/envs/cai.py`). No speed cap, no target speed: faster always pays more, leaving the line pays less.
- **Finish:** +10 only for a straight finish (|β|, |α| ≤ 5°, |Ω| ≤ 10°/s); crossing the line sideways ends the episode without it. No crash penalty: a crash loses the rest of the course's progress (exp07's −300 made the agent crawl).
- **γ = 0.99** (≈ 10 s, the whole manoeuvre) instead of 0.98: with 0.98 a crash 3 s later barely counts, which is how Cai's uncapped speed reward failed in exp07.
- **Reference:** Fig. 9 traced again, every 1 m (`tools/digitise_fig9.py`, `src/reference/tavernini_gravel_rwd_1m.csv`). It is only a guide here (line, heading and slip to follow, speed in the observation).
- **Two starts:** `warm` from exp07's best Tavernini checkpoint (9.73 s, 150k; 10.17 s zero-shot on the new reference), `scratch` from a fresh SAC.

**The target can't reproduce 9.215 s by itself.** Driven exactly along the line, the traced speeds take 9.36 s (5 m trace: 9.51 s). The figure can only be read to about ±1 km/h (the trace reads 55.9 km/h at the start and 45.0 at the exit; paper 55 and 44), and around the 14 km/h apex that alone moves the time by ±0.15 s. So exp08 benchmarks against the paper's 9.215 s, not against the trace.

**Result:** not run yet.

| Run (folder) | Result |
|---|---|
| Warm start (`warm/`) | – |
| From scratch (`scratch/`) | – |

**Caveat for "faster than the paper":** our finish tolerances (5°, 10°/s) are looser than the paper's exact zero, and the steering limits (±0.91 rad, 1 rad/s) are ours (the paper gives none).

**Run:** `python -m experiments.exp08_min_time.train_seeds` (warm and scratch, seed 0, in parallel; 300k steps ≈ 50 min), then `python -m experiments.exp08_min_time.evaluate --start warm` and `--start scratch`.
