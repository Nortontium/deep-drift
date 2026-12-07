# Project context: what we found out so far

This is a summary of the research we did before starting the project: the question, the papers, the environment and the plan. It is the background for everything else in this repo.

## 1. Goal

**Can a reinforcement learning agent that is rewarded only for progress learn to drift on a gravel rally track on its own, and get faster by doing it?**

- The agent never sees a drift and gets no reward for sliding.
- If its lap times fall while its slip angle in the corners rises, it has "reinvented" drifting.
- Main priority: get this working on a **rally (gravel) track**.
- Later, once the agent drifts: switch the surface to asphalt with the same setup, to show that the drift disappears where it is not faster.

## 2. Why rally (and not the Japanese touge)

The original idea was a Japanese mountain road (touge). We dropped it after looking at where drifting actually came from:

- **Rally:** from the 1950s on, Scandinavian rally drivers (Erik Carlsson, Rauno Aaltonen, later Stig Blomqvist's "Scandinavian flick") slid through corners on gravel and snow **because it was faster**.
- **Touge:** Keiichi Tsuchiya, the "Drift King", says himself it is *"not always the quickest way of going around a corner. But it is definitely the most fun."* The touge roads were paved; drifting there was mostly about overtaking and style.
- **Physics:** optimal control (Tavernini et al., below) shows that the fastest way through a corner is a drift **only on loose surfaces** (dirt, gravel). On asphalt, even wet, the fastest line uses grip.

So a gravel track is the environment where drifting *should* emerge from a pure speed reward.

## 3. Key papers

The PDFs are not in the repo (copyright); use the links.

| Paper | Role for us | What we take from it |
|---|---|---|
| **Fuchs et al. 2021**, *Super-Human Performance in Gran Turismo Sport Using Deep RL*, IEEE RA-L ([arXiv:2008.07971](https://arxiv.org/abs/2008.07971)) | RL method and reward | SAC with a course-progress reward and a wall penalty; observations a human driver could perceive; racing line and early braking emerge without demonstrations. PPO failed for them (too much data, premature convergence). Beat the best of 52,303 human players (75.913 s vs 76.062 s). |
| **Cai et al. 2020**, *High-Speed Autonomous Drifting With Deep RL*, IEEE RA-L ([arXiv:2001.01377](https://arxiv.org/abs/2001.01377)) | Proof that RL can drift | SAC drift controller in CARLA, slip angles up to ~30° at >80 km/h. **But:** they rewarded tracking a drift line recorded by a human expert. Our project removes that reference. Action smoothing a_t = K1·a_net + K2·a_{t−1}. 11 h training. |
| **Tavernini et al. 2013**, *Minimum time cornering: the effect of road surface and car transmission layout*, Vehicle System Dynamics 51(10) ([doi](https://doi.org/10.1080/00423114.2013.813557)) | Where drifting is optimal | Optimal control through a 180° hairpin on four surfaces × three drivetrains. Gives us tyre curves and target slip angles/times. |

Supporting papers:

- **Remonda et al. 2024**, *A Simulation Benchmark for Autonomous Racing with Large-Scale Human Data* (Assetto Corsa Gym), NeurIPS D&B ([arXiv:2407.16680](https://arxiv.org/abs/2407.16680)): rpm and gear as observations; plain SAC struggled without a reference line; manual shifting called an open problem.
- **Chen et al. 2019**, DRL for powertrain control (ITSC): discrete shift up/down with DQN. Only relevant if we ever add gears.
- **Haarnoja et al. 2018**, *Soft Actor-Critic* ([arXiv:1801.01290](https://arxiv.org/abs/1801.01290)).

## 4. Tavernini et al. in numbers

### Why gravel favours drifting

The tyre force follows the Pacejka Magic Formula
μ = D · sin(C · arctan(Bσ − E(Bσ − arctan Bσ))), with combined slip σ.

- **Asphalt:** grip has a **peak** at small slip and drops after it → sliding loses grip.
- **Dirt/gravel:** grip keeps rising with slip, **no peak** → sliding costs nothing, so a large slip angle can be faster.

| Surface | B | C | D (peak μ) | E |
|---|---|---|---|---|
| Dry asphalt | 6.8488 | 1.4601 | 1.0 | −3.6121 |
| Wet asphalt | 11.415 | 1.4601 | 0.6 | −0.20939 |
| Dirt | 15.289 | 1.0901 | 0.6 | 0.86215 |
| **Gravel** | 1.5289 | 1.0901 | 0.6 | −0.95084 |

### Optimal results through the hairpin (radius 10 m, entry 55 km/h)

| Surface | Drive | Max slip angle β | Time |
|---|---|---|---|
| Dry asphalt | AWD / FWD / RWD | < 6° | 6.140 / 6.223 / 6.510 s |
| Wet asphalt | AWD / FWD / RWD | < 6° | 7.375 / 7.601 / 8.094 s |
| Dirt | AWD / FWD / RWD | 45° / 15° / 30° | 7.400 / 7.860 / 8.369 s |
| **Gravel** | AWD / FWD / RWD | > 60° / 40° / > 50° | 7.850 / 8.572 / 9.215 s |

- The optimal drift starts with **trail-braking** (braking while turning in), followed by throttle and counter-steer. No handbrake needed.
- Vehicle: 1300 kg, yaw inertia 2000 kg·m², CG–front axle 0.96 m, CG–rear axle 1.53 m, CG height 0.5 m, wheel radius 0.28 m, max power 110 kW.

## 5. Environment: Gym-Khana

[Gym-Khana](https://gym-khana.readthedocs.io/) (`pip install gymkhana`, v1.2.0, MIT, built on F1TENTH gym) is a Gymnasium environment for "race, drift, and recover". We chose it over writing our own simulator and over CARLA.

### What it offers

| We need | Gym-Khana | |
|---|---|---|
| Physics that can slide | Single-track drift model (`model: "std"`): 9 states [x, y, δ, v, ψ, ψ̇, β, ω_f, ω_r], PAC2002 Pacejka tyres, combined slip | built in |
| Gravel tyre curve | Peak `tire_p_dy1`, shape `tire_p_cy1`, curvature `tire_p_ey1`, stiffness `tire_p_ky1` (+ `dx/cx/ex/kx` for longitudinal) → Tavernini's coefficients can be entered directly | parameter |
| Drivetrain | Engine torque split `T_se`: 0 = RWD, 0.5 = AWD, 1 = FWD (`T_sb` for brakes) | parameter |
| Power limit | Above `v_switch` the max acceleration falls as `a_max · v_switch / v` (constant power) | parameter |
| Car | Mass `m`, inertia `I_z`, axle distances `lf`/`lr` | parameter |
| Reward for speed only | Progress along the centreline × `progress_gain` (5), −50 for leaving the track | built in |
| Driver-level observations | Observation type `"drift"` (31 values): velocities, yaw rate, slip angle, wheel speeds, look-ahead curvature, … | built in |
| Speed | ~1,500 steps/s on one laptop core (CPU only) | measured |
| Tracks | F1TENTH circuits included; own tracks via `Track.from_track_path` | some work |

Presets: `GKEnv.fullscale_vehicle_params()`, `f1tenth_std_vehicle_params()`, `f1tenth_std_drift_bias_params()`.
Actions: `["accl", "steering_angle"]` (signed acceleration, negative = brake). No gears, no handbrake — none of our core papers need them.

### Known issues (found while testing)

- The car **barely pulls away from standstill** (stuck at ~0.2 m/s) → start episodes rolling: `env.reset(options={"states": np.array([[x, y, δ, v, yaw, yaw_rate, slip]])})` (STD model only).
- Full-size preset steers slowly (`sv_max` = 0.4 rad/s) → too slow for counter-steering, needs a higher value.
- RWD **wheelspin runs away** without a lower power limit → lower `v_switch`.
- Hand-tuned controllers did **not** manage to hold a stable drift. Whether the model supports one is the first thing to test (plan step 2).
- **No slopes** (flat 2D) and **one grip value for the whole track** — fine for rally, would matter for a touge.
- The renderer is PyQt6. Camera following the car: `renderer.active_map_renderer = "car"`, `follow_agent_flag = True`, `agent_to_follow = 0`.

See [`demo/`](../demo) for a runnable first look.

### Alternatives we looked at

- **Own simulator** (with gears, handbrake, touge): too much effort, and not needed for the question.
- **CARLA** (used by Cai et al.): 3D roads, grip zones and gears, but
  - CARLA 0.9.x (PhysX): tyre force rises and saturates — no way to set the curve shape from Python; a custom tyre needs C++ and rebuilding CARLA.
  - CARLA 1.0 (Unreal 5, Chaos physics): has a `lateral_slip_graph` in Python, but its meaning and effect are undocumented, and Cai's drift results (PhysX) don't carry over.
  - Full game engine per instance, needs a GPU with ≥ 8 GB; Cai needed 11 h per run.
  - → Gym-Khana is the better fit because the tyre curve is exactly what decides whether drifting pays off.

## 6. Learning: Soft Actor-Critic

| | Choice |
|---|---|
| State | What a driver feels and sees: speeds, yaw rate, slip angle, wheel speeds, steering angle, track-edge distances, curvature ahead |
| Action | Continuous: steering angle, signed acceleration |
| Reward | Progress along the centreline, −50 for leaving the track. **No term for slip or drifting.** |
| Episode | Ends at the finish or when the car leaves the track |
| Algorithm | SAC (Stable-Baselines3). Its entropy bonus keeps the agent exploring, so it keeps trying slides instead of settling on the first safe grip line. |

Starting hyperparameters:

| Setting | Value | Source |
|---|---|---|
| Networks | Actor and both critics: 2 hidden layers × 256 ReLU | Fuchs et al., original SAC |
| Learning rate | 3 × 10⁻⁴ | Fuchs et al. |
| Discount γ | 0.98 | Fuchs et al. |
| Replay buffer / batch | 10⁶ / 256 | SB3 defaults (Fuchs: 4 × 10⁶ / 4,096) |
| Entropy temperature α | automatic, target entropy −2 | Haarnoja et al. |
| Control rate | 10 Hz policy, 100 Hz physics | Fuchs et al. trained at 10 Hz |
| Action smoothing (if steering jitters) | a_t = K1·a_net + K2·a_{t−1} | Cai et al. |

Training runs on the **OTH Linux GPU server**: several Gym-Khana copies in parallel on the CPU cores, networks on the GPU. 3 seeds per setting.

## 7. Plan

1. **Build the rally track.** Gym-Khana with Tavernini's gravel tyre curve, a RWD car and his 10 m hairpin as the first track. Check by hand that the car slides.
2. **Feasibility check.** Reward an agent for holding ~25° slip angle (as Cai et al.). If it learns to, the model supports controlled drifts.
3. **Main experiment.** SAC with the progress reward only on the gravel hairpin. Goal: the agent drifts on its own and its times fall as it does.
4. **Get faster.** Curriculum, hyperparameters, longer runs; move from the hairpin to a full rally stage. Compare slip angles and times with Tavernini's targets.
5. **Later:** same setup on asphalt, to show the drift disappears where it isn't faster.

Metrics: lap time over training, max/mean slip angle β in corners, share of time with counter-steer (drift vs spin vs understeer), crash rate and spread across seeds.

## 8. Risks

| Risk | Fallback |
|---|---|
| The model may not allow a stable drift | Plan step 2 tests this first; then tune tyre and steering parameters, or implement Tavernini's model ourselves |
| Progress-only reward learns too slowly (Remonda: plain SAC failed without a reference line) | Start on a single hairpin, then longer tracks; recorded reference line as a last resort (like Cai) |
| Simulator quirks (standstill, wheelspin) | Start rolling, lower `v_switch` |
| Gravel is only a tyre curve (no ruts, loose stones) | Same level of detail as Tavernini; state it as a limitation |
| Gym-Khana needs Python 3.10–3.12 | Separate venv on laptops and on the server |
