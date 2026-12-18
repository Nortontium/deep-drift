# Learnings

Important findings for future implementations and optimisations. Short entries only.

## Gym-Khana bugs and pitfalls (fixed in `src/envs`)

- **Locked wheels stay locked.** Under hard braking a wheel speed can overshoot below 0; the drift model then freezes it, so throttle has no effect and the car rolls backwards. Fix: clamp `state[7:9]` (ω_f, ω_r) to ≥ 0 after every physics step (`CarEnv.step` in `src/envs/base.py`).
- **Observation bounds are for 1:10 tracks.** `frenet_n` clipped at ±1.1 m, track widths at 2.2 m, look-ahead only 10 × 0.3 m = 3 m. For a full-size car we set `frenet_n` to ±width/2, curvature to ±0.5, and `lookahead_ds = 3.0` (30 m ahead). Check bounds whenever track or car scale changes.
- **Preset combined-slip shifts** (`tire_r_vy1`, `tire_r_hy1`, `tire_r_by3`) make the car yaw when braking or accelerating straight. Set to 0.
- **Only closed tracks.** The centreline spline always closes the loop, so an open track gets a fake closing segment. Hairpin is built as a stadium loop; the episode ends at `finish_s`, and the finish check uses a window so the loop's start (s ≈ track length) does not count as finish.
- **Braking drives the car backwards** at standstill: the preset has `v_min = −13.9` (reverse gear). With our own rewards Gym-Khana's reverse penalty no longer applies, so an agent could exploit it. Set `v_min = 0`.
- **Full-scale preset is FWD** (`T_se = 1`). RWD is `T_se = 0`.
- **Normalised actions** are `[steering, accel]` in [−1, 1]; positive steering = left. In observations `frenet_n` > 0 = left of centre.

## Physics

- **Tavernini's gravel tyre is very soft:** μ ≈ 0.17 at 10° slip, ≈ 0.5 only at 40°. Gym-Khana derives B = K / (C·D), so stiffness K = B·C·D (lateral K negative). Consequence: fast cornering on gravel is always a slide; grip-style driving is limited to about a_lat ≈ 2.5 m/s².
- **RWD wheelspin ran away** (wheel surface speed > 500 m/s): Gym-Khana's engine torque `m · R_w · accel` ignores wheel speed, and `v_switch` limits power by *car* speed only. Fixed with an engine power limit at the driven wheels, `torque · ω ≤ P` plus rev limiter (`max_drive_accel`, applied each physics step in `CarEnv.step` in `src/envs/base.py`). Wheel now settles at ≈ 33 m/s surface speed: on gravel only ≈ 0.6 × rear axle load ≈ 2.3 m/s² is transferable, 110 kW is more, so the surplus becomes slip. Traction control was rejected on purpose: it would take away what the agent should learn.
- Straight-line braking on gravel reaches about 5.5 m/s².

## Differences to Tavernini's model (cannot be matched in Gym-Khana)

Track (30 m straights, 10 m road, finish at 10π + 60 m), mass, inertias, CoM position and height, wheel radius, 110 kW, brake split (60 % front) and tyre curves match Tavernini et al. 2013 (Table 2, Section 4). These do not:

- **Air drag** (K_D = 0.2107 kg/m) is missing. About 50 N at 55 km/h, small.
- **Tyre relaxation length** (0.5 m) is missing: Gym-Khana's tyre forces react instantly.
- **Suspension time lag** (τ_N = 0.25 s) is missing: load transfer is instantaneous. The car may react more nervously than the paper's.
- **Combined slip:** paper uses the similarity method, Gym-Khana PAC2002 with its own combined-slip factors.
- **Driver limits:** the paper limits steering angle, steering rate and torque rate but gives no numbers. We keep s_max 0.91 rad and 1 rad/s.
- **Finish condition:** the paper requires driving straight and parallel to the centre line at the finish; we only check crossing the line.
- The car values (brake split 0.6, axle inertia 1.8, `h_cg` 0.5) also apply to the circle: exp03–exp05 were run before this change (brake split 0.76, axle inertia 1.7).

## Baselines (gravel hairpin as in the paper, RWD, 55 km/h rolling start)

| Agent | Result |
|---|---|
| Random (exp01) | 0/50 finished; random steering averages out, the car goes straight off at the start of the curve |
| Simple, a_lat 2.0 (exp02) | finished in **18.11 s**, max slip 32°; off track from a_lat 2.5 on |
| **Paper optimum** (Tavernini Table 4) | **9.215 s**, exit 44 km/h, peak slip > 50° |

On the 20 m / 8 m track the simple agent reached 12.83 s. The longer track alone makes it much worse, the car values change nothing (checked by swapping them back). Cause: on the 30 m exit straight the 30 m look-ahead sees no curve, so the agent goes full throttle at ≈ 3 m/s while still turning; the rear wheels spin (8.6 m/s surface speed at 5 m/s) and the car power-oversteers to 20–30° slip. On the shorter track the closing turn kept it slow.

## RL findings

- **Slip reward alone is hackable (exp03, 100k steps).** SAC braked to 0 m/s within 1.7 s and held the steering at ~23°: at standstill Gym-Khana's kinematic blend makes β depend only on steering, so β sat at −31° ± 1° for ≈ 0.7 reward/step with zero crash risk. Any reward on β must require speed (e.g. scale by v, end the episode when the car stops).
- SAC itself learned fast: return plateau after ~22k steps, critic loss < 1, α settles ≈ 0.04. 100k steps ≈ 11 min on a MacBook (CPU, ~150 fps).
- **Speed-gated slip reward is much harder** (`· min(v/8, 1)`, end below 2 m/s): after 100k steps still −50 in most episodes; time on track rising (1.5 → 14 s), speed settles at ≈ 4 m/s, β reaches −25° only in phases. Policy rotates continuously (spin at low speed) instead of holding a drift. Next: longer training before changing the reward.
- **300k steps, speed-gated slip reward: no drift learned.** Best phase ~150–175k (up to 17 s on track), then fell back to ~10 s. Final policy: steering swings ±50°, bang-bang throttle, car body rotates continuously (2–5 full spins per episode) while sliding along the circle at 4–6 m/s. Mean β per episode ≈ −5° only because wrapped spin angles average out. SAC internals were healthy (critic loss < 10, α ≈ 0.04): a local optimum, not a broken training. Open question: does the model allow a steady 25° drift at all (steering rate 1 rad/s, 10 Hz)?
- **SB3 Monitor pitfall:** given a path that is an existing folder, Monitor writes `folder/monitor.csv` instead of `folder.monitor.csv`. Use a fixed file name (`logs/seedN/train.monitor.csv`).
- **A steady drift is physically possible (exp04 physics check, no RL).** Car started in a −25° drift on the R10 gravel circle: fixed inputs hold it at most 3.5 s (drift is unstable open-loop), but a simple feedback controller (δ = −5° + 2·(β − β_target), throttle 0.1 + 0.3·(6 − v)) holds β = −20.3° ± 0.4° at 6 m/s for the full 20 s, radius 11.2 m, at the agent's own limits (10 Hz, 1 rad/s steering). Steering rate 4 rad/s or 100 Hz change nothing. Only 2 of 81 controller settings succeed → the drift region is narrow. So exp03's failure is an exploration/learning problem, not the model.
- **Starting in the drift solves it (exp05, 300k steps, penalty −10).** Random start β −30…−20°, 5–7 m/s. The 25k checkpoint holds 5–8 s, from **50k on every checkpoint holds the full 20 s** (5/5 eval episodes). In training 100 % full episodes from ~250k. Return 140 > exp04 controller (~117) because SAC speeds up to 5.7 m/s (speed factor in the reward). β ≈ −24° ± 1°, but no counter-steer: δ ≈ +3° (into the turn) with 10 Hz steering chatter, front and rear both sliding. Confirms exp03 was an exploration problem. Open: initiating the drift from a normal start.
- **Hand-written driver can't fly Tavernini's manoeuvre (exp06, 108 gain settings, none finished).** The driver follows the paper's slip angle, speed and steering over arc length (Fig. 9 RWD, read from the figure's pixels: peak β ≈ 54° at s = 40 m, min ≈ 14 km/h at s = 45 m; `src/reference/`) with feedback. With gentle speed control it builds up the slip like the paper (−55° at s = 35 m, paper −51°) but is far too fast (41 km/h at s = 30 m, paper 29) and slides out over the outer edge at s ≈ 45 m. Braking harder gets closer to the paper's speed (32 km/h at s = 30 m) and further (s = 62 m), but the car spins (up to 244°): braking at 20–40° slip turns the car around here, while the paper's optimal driver brakes hard at that slip without spinning. Possible reasons: Gym-Khana reacts instantly (no tyre relaxation, no suspension lag), so the paper's optimum may not be drivable in our model, or the driver is too crude. Inconclusive by design: only success would have proved the manoeuvre exists.
- **exp07 follows Cai et al. 2020, adapted to the hairpin** (`src/envs/cai.py`). Reference trajectory = Tavernini's speed and slip (Fig. 9) plus the driving line read from Fig. 9's map (up to ≈ 4 m inside the centreline around the apex; driven at the paper's speed it takes 9.51 s, paper 9.215 s). As in Cai: 42-value error-based state with vector field guidance and 10 reference points ahead, reward from cross-track, heading and slip errors (Eq. 6–7), action smoothing (K₁ = diag(0.1, 0.3)), steering ±0.8, SAC 512-256 / 256-256, batch 512. Deviations: brake allowed (Cai: throttle 0.6–1); speed factor capped at the reference speed plus a speed-error term (Cai's unbounded factor v rewards overspeed, exp06's failure); halved below half the reference speed instead of 6 m/s; weights 0.4/0.4/0.2 (+0.2 speed); look-ahead every 3 m; ends when leaving the 10 m road; one track, no randomisation. Replaces the earlier speed/slip-only exp07. Untested assumption: Cai's smoothing constants are per control step and Cai does not give his step size; at our 10 Hz, K₂ = 0.9 gives the steering a time constant of ≈ 1 s (counter-steer from −15° to +13° takes ≈ 0.6 s at full command). If the agent fails at the counter-steer, try K₁/K₂ = 0.3/0.7 (in Cai's own grid) first. The state has no reference speed ahead (as in Cai Eq. 2); if braking fails, adding it is the next candidate.
- **Easy reference** (`easy_reference`): the paper's manoeuvre made milder for a first test, peak slip 30° (Tavernini's Fig. 1 rally driver: 25°; Cai: 23–29°), slowest 25 km/h (Fig. 1 driver: 26), line 75 % as far inside. exp07 trains on it by default (`--reference paper` for the full one). The exp06 driver can't fly it either (0/108): with full braking it locks the wheels on gravel and spins; with the brake limited to ≈ 5 m/s² (a probe, not in the code) it matches the speed exactly (25 km/h) but slides wide (slip 36° vs 29°, radius 9 → 15 m) and leaves at the outer edge at s ≈ 43 m. In a drift the line is held with the throttle (RWD: more throttle rotates the car in); the hand-written driver only steers for slip and uses the throttle for speed. Drivability of the easy line is not proven by this, only that this driver can't do it.
