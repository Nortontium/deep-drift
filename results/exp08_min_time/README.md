# exp08: follow Tavernini's optimal line as fast as possible

**Status: closed.** A side experiment ("what happens if we push for speed?"), not a goal of the project; not optimised further.

**Question:** with a reward that pays for time instead of matching the target speed, does SAC reach the paper's 9.215 s on the paper's line, or beat it?

**Why:** exp07 proved SAC can drive the drift (best 9.73 s on Tavernini's model) but could not get faster than its target: the capped reward never pays for beating it, and the finish rule carried no reward.

**Setup:** Tavernini's own car model (`src/envs/tavernini/`), gravel, RWD, 55 km/h rolling start, the paper's road-edge rule. Cai's state, action smoothing and networks as in exp07; spin limit 90°. Changes (`experiments/exp08_min_time/config.py`):
- **Reward:** metres gained along the road per step × (0.4 r_line + 0.4 r_heading + 0.2 r_slip) (`progress_reward` in `src/envs/cai.py`). No speed cap, no target speed: faster always pays more, leaving the line pays less.
- **Finish:** +10 only for a straight finish (|β|, |α| ≤ 5°, |Ω| ≤ 10°/s); crossing the line sideways ends the episode without it. No crash penalty: a crash loses the rest of the course's progress (exp07's −300 made the agent crawl).
- **γ = 0.99** (≈ 10 s, the whole manoeuvre) instead of 0.98: with 0.98 a crash 3 s later barely counts, which is how Cai's uncapped speed reward failed in exp07.
- **Reference:** Fig. 9 traced again, every 1 m (`tools/digitise_fig9.py`, `src/reference/tavernini_gravel_rwd_1m.csv`). It is only a guide here (line, heading and slip to follow, speed in the observation).
- **Two starts:** `warm` from exp07's best Tavernini checkpoint (9.73 s, 150k; 10.17 s zero-shot on the new reference), `scratch` from a fresh SAC.

**The target can't reproduce 9.215 s by itself.** Driven exactly along the line, the traced speeds take 9.36 s (5 m trace: 9.51 s). The figure can only be read to about ±1 km/h (the trace reads 55.9 km/h at the start and 45.0 at the exit; paper 55 and 44), and around the 14 km/h apex that alone moves the time by ±0.15 s. So exp08 benchmarks against the paper's 9.215 s, not against the trace.

**Result (seed 0, 300k steps each): both learn the drift and the straight finish, but neither gets faster than ≈ 10.1 s, slower than exp07 (9.73 s) and the paper (9.215 s).**

| Run (folder) | Result |
|---|---|
| **From scratch (`scratch/`)** | finds a drift by itself: first full run at 25k (off at s = 90 m), sideways at the finish at 50k, **clean finishes from 75k on: best 10.08 s (100k, 200k), final 10.24 s**. Peak slip only 36–41° (paper 54°): a shallower drift than the paper's. Line error 0.18 m, heading error 6°. Never spins after 50k; 100 % clean finishes in training from 250k |
| **Warm start (`warm/`)** | starts at 10.17 s (zero-shot) but has to unlearn exp07's sideways finish: 96–98 % of training runs cross the line sideways up to 125k (its checkpoints miss by a few degrees and ≈ 8°/s yaw rate), then the straight finish takes over (51 % at 150k, 99 % at 300k). **Best and final 10.09 s**, peak slip 51–58° (paper 54°), line error 0.17 m, heading error 2.4°: the closest to the paper's manoeuvre of all runs, but not faster |

**Where the time goes** (225k checkpoints vs. the traced target, which takes 9.32 s on this line): both hold the line (lateral offset within ≈ 0.5 m of the target's everywhere), the loss is speed. Scratch brakes too deep before the apex (16 instead of 20 km/h at s = 40 m) and accelerates out too softly (38 instead of 45 km/h at the finish): +0.74 s. Warm brakes too early on the way in (24 instead of 31 km/h at s = 30 m), then matches the target: +0.91 s. Times flat from ≈ 150k on in both runs.

**Why (most likely the reward, not the learning):** every run covers the same 91 m, so the undiscounted sum of the progress reward is the same however fast the car goes. Only γ makes speed pay: arriving 0.8 s (8 steps) earlier is worth a few percent of the return, while a crash loses all remaining progress. Braking early and keeping a margin is the cheap answer. exp07's reward named the target speed explicitly, which is why it got closer (9.73 s). Next candidate: a time-dependent finish bonus (e.g. +20 per second under 11 s, straight finish only), continued from these checkpoints.

**Files:** per run `figures/training_seed0.png`, `figures/sac_internals_seed0.png`, `figures/eval_seed0.png` (every checkpoint vs. Fig. 9), `gifs/run_seed0.gif` (final model); `scratch/gifs/progress_100k.gif` (first clean finish, 10.08 s) and `warm/gifs/progress_150k.gif` (first clean finish of the warm run). Further checkpoint GIFs are kept locally only.

## Run 2: speed floor and time bonus (`floor_warm/`, `floor_scratch/`)

**Change** (`--reward floor`): a one-sided speed term joins the line, heading and slip terms (it drops when the car is slower than the traced speed, never when faster), and the straight-finish bonus grows by +20 per second under 11 s (run 1's 10.09 s: +28 in total; the paper's 9.215 s: +46). `floor_warm` continues from run 1's warm final model (10.09 s), `floor_scratch` starts fresh. Everything else as run 1.

**Result (seed 0, 300k steps each): faster than every earlier run on Tavernini's model, best 9.61 s (paper 9.215 s, traced target 9.36 s), with few crashes.**

| Run (folder) | Result |
|---|---|
| **Warm (`floor_warm/`)** | every checkpoint finishes cleanly; 9.86 s at 75k, 9.66 s at 100k, **best 9.61 s at 175k**, final 9.80 s (checkpoints vary 9.6–10.0 s). Peak slip 53–63° (paper 54°), slowest 12–15 km/h (paper 14), line error 0.3–0.5 m, heading error 2–3°. Spins 0–5 % of training episodes; in the last 25k steps it got less stable (69 % clean finishes, 15 % sideways, 7 % spun) while still at 9.6–9.8 s: the time bonus pushes it towards the limit |
| **Scratch (`floor_scratch/`)** | clean finishes from 50k (run 1: 75k), 93 % of training runs by 75k (run 1: 19 % at 50k); **best 9.85 s at 275k**, final 9.91 s. Drift deepens from 36° to 50° over training. One crash phase around 200k (7 % spins), recovered by 225k |

**Where the warm model at 175k still loses** (vs. the traced target, which takes 9.36 s): it brakes from s ≈ 6 m (run 1: 3 m; the paper holds 55 km/h to ≈ 10 m), so it is ≈ 5 km/h slower at s = 10–15 m; through the corner it matches the target and gains back at the apex; on the exit it is 1–2 km/h slower and crosses the line at 43 instead of 45 km/h. Total +0.25 s on the target (run 1: +0.73 s). The remaining ≈ 0.15 s between the target and 9.215 s is the figure's reading accuracy and can't be learned.

| On Tavernini's model | Best | Final model |
|---|---|---|
| exp07 (capped tracking reward) | 9.73 s | sideways at finish |
| exp08 run 1, progress reward (warm / scratch) | 10.09 / 10.08 s | 10.09 / 10.24 s |
| **exp08 run 2, + speed floor + time bonus (warm / scratch)** | **9.61** / 9.85 s | 9.80 / 9.91 s |
| Paper | 9.215 s | |

Files: `floor_*/figures/` as run 1; `floor_warm/gifs/progress_175k.gif` (best, 9.61 s), `floor_warm/gifs/progress_100k.gif`, `floor_*/gifs/run_seed0.gif` (final models). One seed each.

**Not pursued (ideas if this is ever picked up again):** the best model still brakes softly from s ≈ 6 m in two stages and is too slow at the turn-in (27 instead of 31 km/h at s = 30 m), although the car could brake 55 → 31 km/h in 14.5 m. A steeper, heavier speed floor (dense signal where the braking happens) plus a lower entropy target (less noise, so less safety margin) would be the next run; then seeds 1 and 2. Training longer alone is unlikely to help: run 2's time was flat from ≈ 100k to 300k steps.

**Caveat for "faster than the paper":** our finish tolerances (5°, 10°/s) are looser than the paper's exact zero, and the steering limits (±0.91 rad, 1 rad/s) are ours (the paper gives none).

**Run:** `python -m experiments.exp08_min_time.train_seeds [--reward floor]` (warm and scratch, seed 0, in parallel; 300k steps ≈ 50 min), then `python -m experiments.exp08_min_time.evaluate [--reward floor] --start warm` and `--start scratch`. Run 2's warm start needs run 1's local `warm/models/sac_seed0_final.zip`.
