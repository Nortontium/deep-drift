# deep-drift
A project trying to get a Deep Reinforcement Learning agent to "reinvent" drifting under optimal conditions.

Reinforcement Learning group project, WiSe 26/27 (Prof. Dr.-Ing. Maike Stern).

**Question:** can an RL agent that is rewarded only for progress learn to drift on a gravel rally track on its own, and get faster by doing it?

- [`docs/CONTEXT.md`](docs/CONTEXT.md): what we found out so far: papers, why rally, the environment (Gym-Khana), the RL setup (SAC) and the plan
- [`docs/LEARNINGS.md`](docs/LEARNINGS.md): bugs, physics insights and baselines found while building
- [`demo/`](demo): a first look at the environment you can run on your own machine

## Structure

| Path | Content |
|---|---|
| `src/envs/vehicle.py` | Tavernini's car and tyre curves (4 surfaces, RWD/AWD/FWD), engine power limit |
| `src/envs/base.py` | Shared env: Gym-Khana setup, rolling start, 10 Hz actions, fixes |
| `src/envs/tavernini/` | Tavernini's own 14-state car model (drag, suspension lag, tyre relaxation, combined slip) as a second physics for the hairpin |
| `src/envs/track_builder.py` | Closed-loop track from centreline points |
| `src/envs/hairpin/`, `src/envs/circle/` | Tracks with their `make_env()` |
| `src/envs/rewards.py` | Reward wrappers (e.g. slip-angle reward for the drift test) |
| `src/agents/` | Random, simple rule-based, trained SAC (`SACAgent`) |
| `src/rollout.py` | Agent evaluation (not training): plays episodes with any agent (`act(obs)`) and records the same data, so all agents are compared the same way |
| `src/plotting.py` | Same figures for every experiment: trajectories, slip angle, learning curve |
| `experiments/expNN_name/` | `run.py` per experiment (RL: `train.py` + `evaluate.py`) |
| `results/expNN_name/` | Per experiment: `README.md` (question, setup, result), `figures/`, `gifs/` (runs to watch and compare); models and logs are not committed |

| Experiment | What |
|---|---|
| `exp01_random_hairpin` | Random agent (baseline) |
| `exp02_simple_hairpin` | Rule-based agent, sweep over cornering speed (18.11 s best on the paper's track; paper optimum 9.215 s) |
| `exp03_drift_feasibility` | SAC on a gravel circle, rewarded for holding β ≈ 25° (plan step 2) |
| `exp04_drift_physics_check` | No RL: can a steady 25° drift be held at all? (yes, with feedback) |
| `exp05_drift_hold` | SAC starting already in a drift: from when on can it hold it? |
| `exp06_reference_driver` | Hand-written driver following Tavernini's fastest gravel manoeuvre (none of 108 settings finishes) |
| `exp07_cai_reference` | SAC with Cai et al.'s trajectory-following method (adapted), following Tavernini's line, speed and slip |
| `exp08_min_time` | SAC on Tavernini's line and car model with a reward that pays for time: does it reach or beat the paper's 9.215 s? |
| `exp09_speed_only` | Preview of the plan's main agent: progress reward only, no reference. The drift and counter-steer emerge on their own (10.97 s to the line) |

## Quick start

Needs Python 3.10–3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Experiments run from the repo root:

```bash
python -m experiments.exp02_simple_hairpin.run
python -m experiments.exp06_reference_driver.run       # ≈ 20 s
python -m experiments.exp06_reference_driver.run --reference easy
python -m experiments.exp07_cai_reference.train        # easy reference, 300k steps ≈ 35 min
python -m experiments.exp07_cai_reference.evaluate     # figures + GIF
python -m experiments.exp07_cai_reference.train --reference paper   # full paper manoeuvre
python -m experiments.exp07_cai_reference.train --reference paper --physics tavernini   # on Tavernini's car model
python -m experiments.exp07_cai_reference.train_seeds  # proof experiment: 3 seeds in parallel, stop rule
python -m experiments.exp07_cai_reference.evaluate --seeds 0 1 2
python -m experiments.exp08_min_time.train_seeds     # warm start + from scratch in parallel, 300k ≈ 50 min
python -m experiments.exp08_min_time.evaluate --start warm
python -m experiments.exp09_speed_only.train          # progress reward only, 300k ≈ 50 min
python -m experiments.exp09_speed_only.evaluate
```

Tests: `python -m pytest`.

The Gym-Khana demo runs from its folder: `cd demo && python demo.py`.
