# Learnings

Important findings for future implementations and optimisations. Short entries only.

## Gym-Khana bugs and pitfalls (fixed in `src/envs`)

- **Locked wheels stay locked.** Under hard braking a wheel speed can overshoot below 0; the drift model then freezes it, so throttle has no effect and the car rolls backwards. Fix: clamp `state[7:9]` (ω_f, ω_r) to ≥ 0 after every physics step (`HairpinEnv.step`).
- **Observation bounds are for 1:10 tracks.** `frenet_n` clipped at ±1.1 m, track widths at 2.2 m, look-ahead only 10 × 0.3 m = 3 m. For a full-size car we set `frenet_n` to ±width/2, curvature to ±0.5, and `lookahead_ds = 3.0` (30 m ahead). Check bounds whenever track or car scale changes.
- **Preset combined-slip shifts** (`tire_r_vy1`, `tire_r_hy1`, `tire_r_by3`) make the car yaw when braking or accelerating straight. Set to 0.
- **Only closed tracks.** The centreline spline always closes the loop, so an open track gets a fake closing segment. Hairpin is built as a stadium loop; the episode ends at `finish_s`, and the finish check uses a window so the loop's start (s ≈ track length) does not count as finish.
- **Full-scale preset is FWD** (`T_se = 1`). RWD is `T_se = 0`.
- **Normalised actions** are `[steering, accel]` in [−1, 1]; positive steering = left. In observations `frenet_n` > 0 = left of centre.

## Physics

- **Tavernini's gravel tyre is very soft:** μ ≈ 0.17 at 10° slip, ≈ 0.5 only at 40°. Gym-Khana derives B = K / (C·D), so stiffness K = B·C·D (lateral K negative). Consequence: fast cornering on gravel is always a slide; grip-style driving is limited to about a_lat ≈ 2.5 m/s².
- **RWD wheelspin ran away** (wheel surface speed > 500 m/s): Gym-Khana's engine torque `m · R_w · accel` ignores wheel speed, and `v_switch` limits power by *car* speed only. Fixed with an engine power limit at the driven wheels, `torque · ω ≤ P` plus rev limiter (`max_drive_accel`, applied each physics step in `HairpinEnv.step`). Wheel now settles at ≈ 33 m/s surface speed: on gravel only ≈ 0.6 × rear axle load ≈ 2.3 m/s² is transferable, 110 kW is more, so the surplus becomes slip. Traction control was rejected on purpose: it would take away what the agent should learn.
- Straight-line braking on gravel reaches about 5.5 m/s².

## Baselines (gravel hairpin, RWD, 55 km/h rolling start)

| Agent | Result |
|---|---|
| Random (exp01) | 0/50 finished; random steering averages out, the car goes straight off at the start of the curve |
| Simple, a_lat 2.5 (exp02) | finished in **12.83 s**, max slip 18°; spins from a_lat 3 on (no counter-steer, not wheelspin: unchanged by the power limit) |

SAC has to beat 12.83 s.
