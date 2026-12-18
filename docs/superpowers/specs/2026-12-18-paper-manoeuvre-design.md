# Design: can a car drive Tavernini's fastest gravel manoeuvre in our env?

## Why

exp03–exp05 tested holding a steady 25° drift on a circle (exp05: SAC holds it when started in the drift). That is not what the project is after. Tavernini et al. 2013 (`RL/papers/Tavernini2013_MinimumTimeCornering_VSD.pdf`, Fig. 9, Table 4) give the minimum-time manoeuvre for a RWD car on gravel through a 180° hairpin. We want to know whether that manoeuvre can be driven in our Gym-Khana env, first by a hand-written driver, then by a SAC agent.

Target (gravel = tyre 4, RWD):

| | Paper |
|---|---|
| Peak slip β | > 50° (≈ 55°), just before mid-corner (s ≈ 40 m) |
| Slip after the peak | ≈ 20° at s ≈ 60 m, ≈ 10° at the exit |
| Speed | 55 km/h entry, ≈ 20 km/h minimum mid-corner, 44 km/h exit |
| Steering | trail-brake inward until s ≈ 30 m, then counter-steer ≈ 16° for most of the turn |
| Time | 9.215 s |

## Goals

1. The env matches the paper's conditions wherever Gym-Khana allows it; every remaining difference is written down.
2. A reference profile (V, β, δ over arc length s) read off Fig. 9, RWD.
3. exp06: a hand-written driver that tracks the reference (approach B).
4. exp07: SAC rewarded for tracking the reference (approach C).

## Non-goals

- No further steady-drift work on the circle (exp03–exp05).
- No progress-only reward yet (plan step 3 comes after this).
- No AWD/FWD or other surfaces.

## Anti-goals

- Reading exp06 failing as "impossible". A hand-written driver is only a lower bound: if it succeeds, the manoeuvre exists in the env; if it fails, it says nothing about SAC. exp07 runs either way.
- Spending long on tuning exp06: one parameter sweep like exp04, then move on.
- Starting long training runs. The user starts training; first run is 1 seed, 100k steps (≈ 11 min).

## Approaches considered

- **A. Replay the paper's inputs open loop.** Rejected: exp04 showed drifts fall apart open loop within ~3 s, and model differences would make a failure uninterpretable.
- **B. Hand-written driver tracking the paper's V(s), β(s)** with feedback. Chosen as a quick existence check.
- **C. SAC rewarded for tracking the reference** (like Cai et al. with a human drift line). Chosen as the real test.

Order: B, then C (C does not depend on B succeeding).

## Parts

### 1. Match env to the paper

| Item | Paper (Table 2/3, Sec. 4) | Change |
|---|---|---|
| Straights | 30 m | hairpin default `straight=30` |
| Road width | 10 m | hairpin default `width=10` (circle stays 8 m so exp03–exp05 stay valid) |
| Finish | s = 10π + 60 m | follows from the track defaults |
| Brake split | k_t = 0.4 rear → 60 % front | `T_sb = 0.6` |
| Axle inertia | 1.8 kg m² | `I_y_w = 1.8` |
| CoM height | 0.5 m | also `h_cg = 0.5` (`h_s` already 0.5) |

Cannot be matched in Gym-Khana's STD model, document in `docs/LEARNINGS.md`: air drag (0.2107 kg/m), tyre relaxation length (0.5 m), suspension time lag (0.25 s; load transfer is instantaneous), combined-slip formulation (similarity method vs PAC2002), driver steering limits (paper gives no numbers; keep s_max 0.91 rad, 1 rad/s), finish condition (paper: straight and parallel; ours: crossing the line).

Rerun exp01 and exp02 on the new track; update README/LEARNINGS numbers.

### 2. Reference profile

`src/reference/tavernini_gravel_rwd.csv` (or similar): s every 5 m from 0 to 10π + 60, with V [km/h], β [°], δ [°] read by eye off Fig. 9 (green = RWD). Mark in the file header that the values are digitised by eye. A helper interpolates the profile at any s.

### 3. exp06: hand-written reference driver

- Hairpin env, gravel, RWD, agent limits (10 Hz, 1 rad/s).
- Steering: reference δ(s) as feed-forward + correction on β error and lateral position error. Throttle/brake: track V(s).
- Sweep a small grid of gains (as in exp04), report best run.
- Output: time, peak β (and where), min speed, exit speed, next to the paper's values; figure with V, β, δ over s, overlaid on the reference, plus the trajectory.

### 4. exp07: SAC tracking the reference

- Hairpin env with the paper's start (55 km/h, straight).
- Reward per step: closeness of V and β to the reference at the current s, times progress; nothing while spinning (|β| beyond ~90° or yaw rate far from expected); lower crash penalty than −50.
- Same structure as exp03 (`config.py`, `train.py`, `evaluate.py`), same figures plus the reference overlay.
- First run: 1 seed, 100k steps; the user starts it.

## Left to the builder

Exact reward weights and widths, controller structure details, gain grid, file names within the existing layout (`experiments/expNN_name/`, `results/expNN_name/figures/`).

## Git

Branch `feat/paper-manoeuvre` off `main`, Conventional Commits, PR when done.
