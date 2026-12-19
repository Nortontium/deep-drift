# Design: exp07 = Cai et al. 2020, adapted to Tavernini's hairpin

## Why

exp06 showed a hand-written driver cannot fly Tavernini's manoeuvre (too fast, or spins when braking). Cai et al. 2020 (`RL/papers/Cai2020_HighSpeed_Drifting_DRL.pdf`) is a published, working way to teach SAC a drift: follow a reference trajectory with an error-based state and reward. We use it to test whether SAC can learn Tavernini's fastest gravel manoeuvre. It replaces the earlier exp07 (speed/slip-only reward), which is removed.

## Decided

- Follow Cai's method, adapted where our problem differs (user's choice B).
- Reference trajectory: Tavernini Fig. 9, RWD gravel: speed and slip over s (`src/reference/tavernini_gravel_rwd.csv`) plus the driving line n(s) read from Fig. 9's map (new CSV; checked: driven at the paper's speed it takes 9.51 s, paper 9.215 s). Derived per point: x, y, course χ, heading ψ = χ − β, v_x = V cos β, v_y = V sin β.
- State (42, as Cai Eq. 2): δ, τ, e_y, ė_y, e_ψ, ė_ψ, e_β, ė_β, e_vx, ė_vx, e_vy, ė_vy, and 10 reference points ahead (x, y in the car frame, slip). Heading target via vector field guidance, ψ_d = ψ_ref − ψ∞·(2/π)·atan(k·e_y), k = 0.1, ψ∞ = 90° (e_y > 0 = left of the line).
- Reward (Cai Eq. 6–7, adapted): r = min(v, v_ref) · (0.4·r_ey + 0.4·r_eψ + 0.2·r_eβ + 0.2·r_ev); r_ey = exp(−0.5|e_y|), r_eψ and r_eβ as Cai's f(x) with k₂ = 0.1 per degree (negative beyond 90°), r_ev = exp(−0.5|v − v_ref|); halved when v < 0.5·v_ref.
- Action: steering limited to ±0.8, throttle/brake −1…1; smoothing a = K₁·a_net + K₂·a_prev, K₁ = diag(0.1, 0.3), K₂ = diag(0.9, 0.7).
- SAC: policy 512-256, Q 256-256, batch 512, lr 3e-4 (Cai); γ 0.98 and the rest from `train_sac`.
- Episode ends: off track, finish, 40 s.
- First run: 1 seed, 300k steps (≈ 35 min).
- Evaluation: Cai's metrics (C.T.E., H.A.E., max/avg speed, time, SMOS, max slip), reference plot, and a GIF of the run with the paper's line, a ghost of the paper's car and live speed/slip panels.

## Deviations from Cai (documented in code and LEARNINGS)

1. Brake allowed (Cai: throttle 0.6–1): the manoeuvre brakes from 55 to 14 km/h.
2. Speed: factor capped at v_ref, plus a speed-error term (Cai: factor v, unbounded), because exp06 showed overspeed is the failure.
3. "Halve below 6 m/s" → below 0.5·v_ref: the reference itself drops to 4 m/s.
4. Weights 40/40/20 scaled to 0.4/0.4/0.2 (+0.2 speed): same ratios, smaller reward scale.
5. Look-ahead spacing 3 m (Cai does not say).
6. Termination: off track (10 m road) instead of 15 m from the line; no collision barriers.
7. One hairpin, no curriculum over maps, no randomised friction/mass; 10 Hz control.

## Non-goals

Generalisation to other tracks/cars; the progress-only reward (later step).

## Approaches considered

- A. Cai exactly: rejected, speed factor rewards overspeed, the failure seen in exp06.
- B. Cai adapted (chosen).
- Old exp07 (speed/slip only, no line): dropped, user prefers Cai.
