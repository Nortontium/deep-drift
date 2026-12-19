# Paper Manoeuvre Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Match the hairpin env to Tavernini et al. 2013, digitise the paper's gravel/RWD optimum as a reference, and test whether a hand-written driver (exp06) and SAC (exp07) can drive it.

**Architecture:** Env changes live in `src/envs/` (track defaults, `tavernini_params`). The reference is a CSV plus a small loader in `src/reference.py`. exp06 adds `src/agents/reference_driver.py` and a sweep script; exp07 adds a `ReferenceReward` wrapper in `src/envs/rewards.py` and reuses `src/training.py`. Both experiments plot V, β, δ over arc length against the reference.

**Tech Stack:** Python 3.12, gymkhana 1.2.0, gymnasium 0.29, stable-baselines3, matplotlib, pytest (new).

**Spec:** `docs/superpowers/specs/2026-12-18-paper-manoeuvre-design.md`. Paper: `~/Documents/Studium/WISE_26:27/RL/papers/Tavernini2013_MinimumTimeCornering_VSD.pdf` (not committed).

## Global Constraints

- Venv lives outside the repo (path contains `:`): `~/.venvs/deep-drift/bin/python`. All commands run from the worktree root `deep-drift-paper/`.
- Experiments run as modules from the repo root: `python -m experiments.expNN_name.run`.
- Layout: `experiments/expNN_name/`, figures in `results/expNN_name/figures/`; models and logs not committed.
- Sign convention (ours): steering > 0 = left; on the left-hand hairpin a drift has β < 0. Paper: inward steer δ < 0, drift β > 0. So **ours = −paper** for both β and δ.
- Agent limits stay: 10 Hz actions, steering rate 1 rad/s, s_max 0.91 rad.
- Do not touch the circle track or exp03–exp05.
- Training: only smoke runs (≤ 2,000 steps) during implementation. The 100k run is started by the user.
- Conventional Commits, branch `feat/paper-manoeuvre`, commit trailer `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. Sign of β and δ from the reference: a driver or reward using the paper's signs would push the car to drift the wrong way. Test in Task 2.
2. Arc length past the finish/loop seam: `track_s` near s ≈ total loop length must not be read as progress. Test in Task 3 (ReferenceReward must not reward a jump in s).
3. Spinning: wrapped β passing through the reference must not pay. Test in Task 5.
4. Reference queried beyond its range (s < 0 or s > finish): clamp to end values, no NaN. Test in Task 2.
5. Monitor `info_keywords` missing at episode end crashes training: `train_sac` must accept the keys exp07 logs. Covered by the smoke run in Task 6.

---

### Task 1: Match the env to the paper and rerun baselines

**Files:**
- Modify: `src/envs/hairpin/track.py` (defaults `straight=30.0`, `width=10.0`)
- Modify: `src/envs/hairpin/env.py:13` (`track_kw.get("width", 10.0)`)
- Modify: `src/envs/vehicle.py` (`tavernini_params`)
- Modify: `requirements.txt` (add `pytest`)
- Create: `tests/test_env_matches_paper.py`
- Modify: `docs/LEARNINGS.md`, `README.md`, `results/exp01_random_hairpin/figures/trajectories.png`, `results/exp02_simple_hairpin/figures/trajectories.png`

**Interfaces:**
- Produces: `make_hairpin_track()` → `(track, finish_s)` with `finish_s == 60 + 10π`; `tavernini_params(...)` with `T_sb=0.6`, `I_y_w=1.8`, `h_cg=0.5`.

- [ ] **Step 1: Install pytest**, add `pytest` to `requirements.txt`. Run `~/.venvs/deep-drift/bin/pip install pytest`.

- [ ] **Step 2: Write the failing tests** in `tests/test_env_matches_paper.py`:

```python
import numpy as np
from src.envs.hairpin.track import make_hairpin_track
from src.envs.vehicle import tavernini_params

def test_hairpin_matches_paper_geometry():
    track, finish_s = make_hairpin_track()
    assert np.isclose(finish_s, 60 + 10 * np.pi)
    assert np.allclose(track.centerline.w_lefts + track.centerline.w_rights, 10.0)

def test_car_matches_paper_table2():
    p = tavernini_params("gravel", "rwd")
    assert p["T_sb"] == 0.6          # braking 60 % front (k_t = 0.4 rear)
    assert p["I_y_w"] == 1.8
    assert p["h_s"] == 0.5 and p["h_cg"] == 0.5
    assert p["m"] == 1300.0 and p["I_z"] == 2000.0
    assert (p["lf"], p["lr"], p["R_w"]) == (0.96, 1.53, 0.28)
```

- [ ] **Step 3: Run** `~/.venvs/deep-drift/bin/python -m pytest tests/test_env_matches_paper.py -v`. Expected: both FAIL.

- [ ] **Step 4: Implement** the defaults and the three params (comment each with "Tavernini Table 2"). Update the hairpin module docstring (10 m radius, 30 m straights, 10 m road).

- [ ] **Step 5: Run tests.** Expected: PASS.

- [ ] **Step 6: Rerun baselines**: `python -m experiments.exp01_random_hairpin.run` and `python -m experiments.exp02_simple_hairpin.run`. Note the printed numbers.

- [ ] **Step 7: Docs.** In `docs/LEARNINGS.md`: replace the baselines table numbers with the new ones, add the line "Paper optimum (gravel RWD): 9.215 s, exit 44 km/h" under it, and add a section **"Differences to Tavernini's model (cannot be matched in Gym-Khana)"** listing: air drag 0.2107 kg/m missing; tyre relaxation length 0.5 m missing; suspension lag 0.25 s missing (load transfer instantaneous); combined slip PAC2002 vs similarity method; paper's steering limits not given (we keep 0.91 rad, 1 rad/s); finish condition (paper: straight and parallel; ours: crossing the line). Update the exp02 row in `README.md`.

- [ ] **Step 8: Commit**: `feat(env): match hairpin track and car to Tavernini et al.`

### Task 2: Reference profile from Fig. 9

**Files:**
- Create: `src/reference/tavernini_gravel_rwd.csv`, `src/reference/__init__.py`
- Test: `tests/test_reference.py`

**Interfaces:**
- Produces: `load_reference(path=DEFAULT_PATH) -> Reference`; `Reference.at(s: float) -> tuple[float, float, float]` returning `(v [m/s], beta [rad], delta [rad])` in **our** sign convention; attributes `s, v, beta, delta` (numpy arrays, our units and signs).

- [ ] **Step 1: Write the CSV** (paper units and signs, read by eye off Fig. 9, green = RWD; header comment: `# Tavernini 2013 Fig. 9, RWD on gravel (tyre 4). Digitised by eye, about ±3 km/h and ±5 deg. Paper signs: beta>0 drift, delta<0 inward.`):

```
s_m,v_kmh,beta_deg,delta_deg
0,55,0,0
5,55,0,2
10,55,0,0
15,54,2,-5
20,50,5,-10
25,44,10,-8
30,36,20,0
35,28,38,12
40,22,55,17
45,20,45,17
50,21,32,17
55,24,25,17
60,27,20,17
65,30,18,16
70,33,15,16
75,36,13,15
80,39,10,12
85,42,6,6
90,44,2,0
```

Before committing, open the PDF (p. 1545, Fig. 9) and correct any value that is clearly off.

- [ ] **Step 2: Write the failing tests:**

```python
import numpy as np
from src.reference import load_reference

def test_units_and_signs():
    ref = load_reference()
    v, beta, delta = ref.at(40.0)
    assert np.isclose(v, 22 / 3.6)
    assert np.isclose(beta, -np.radians(55))     # ours = -paper
    assert np.isclose(delta, -np.radians(17))    # counter-steer = right

def test_interpolates_between_points():
    v, _, _ = load_reference().at(42.5)
    assert np.isclose(v, 21 / 3.6)

def test_clamps_outside_range():
    ref = load_reference()
    assert np.isclose(ref.at(-5.0)[0], 55 / 3.6)
    assert np.isclose(ref.at(500.0)[0], 44 / 3.6)
    assert not np.isnan(ref.at(500.0)).any()
```

- [ ] **Step 3: Run** `python -m pytest tests/test_reference.py -v`. Expected: FAIL (module missing).

- [ ] **Step 4: Implement** `load_reference` / `Reference` with `np.loadtxt(..., comments="#", skiprows=…)` and `np.interp` (it clamps at the ends).

- [ ] **Step 5: Run tests.** Expected: PASS.

- [ ] **Step 6: Commit**: `feat: Tavernini gravel RWD reference profile`

### Task 3: Arc length in rollouts and reference plot

**Files:**
- Modify: `src/envs/base.py` (add `track_s`, use it in `CarEnv.arc_length`)
- Modify: `src/rollout.py` (record `"s"`)
- Modify: `src/plotting.py` (add `plot_vs_reference`)
- Test: `tests/test_rollout.py`

**Interfaces:**
- Produces: `track_s(gk) -> float` (arc length of the car on the centreline, `gk = env.unwrapped`); `run_episode(...)` result gains key `"s"` (np.ndarray, same length as `"x"`); `plot_vs_reference(track, finish_s, reference, episodes, path, title="")` — 2×2 figure: trajectory, and V [km/h], β [°], δ [°] over s [m], each with the reference as a black dashed line; red = off track.

- [ ] **Step 1: Write the failing test:**

```python
import numpy as np
from src.agents.random_agent import RandomAgent
from src.envs.hairpin import make_env
from src.rollout import run_episode

def test_rollout_records_arc_length():
    env = make_env()
    ep = run_episode(env, RandomAgent(env.action_space, seed=0))
    assert len(ep["s"]) == len(ep["x"])
    assert ep["s"][0] < 0.5
    assert np.all(np.diff(ep["s"][:10]) > 0)   # moving forward at 55 km/h
```

- [ ] **Step 2: Run** it. Expected: FAIL (`KeyError: 's'`).

- [ ] **Step 3: Implement** `track_s`, record `s` in `run_episode`, add `plot_vs_reference` (reuse `draw_track`, `_save`; convert units for display: V ×3.6, angles in degrees).

- [ ] **Step 4: Run tests.** Expected: PASS. Also rerun `python -m experiments.exp02_simple_hairpin.run` to check nothing broke.

- [ ] **Step 5: Commit**: `feat: record arc length and plot runs against a reference`

### Task 4: exp06 hand-written reference driver

**Files:**
- Create: `src/agents/reference_driver.py`
- Create: `experiments/exp06_reference_driver/run.py`
- Test: `tests/test_reference_driver.py`
- Output: `results/exp06_reference_driver/figures/best_run.png`

**Interfaces:**
- Consumes: `load_reference`, `track_s`, `run_episode`, `plot_vs_reference`.
- Produces: `ReferenceDriver(env, reference, k_beta=2.0, k_n=0.05, k_c=0.5, k_v=1.0)` with `act(obs) -> np.ndarray` of shape (2,) in [−1, 1].

Control law (per 10 Hz step; reads true state from `env.unwrapped.sim.agents[0].standard_state`, `n` and heading error `u` from obs denormalised with the env's observation bounds as in `SimpleAgent`):

```
v_ref, beta_ref, delta_ref = reference.at(track_s(gk))
chi   = u + beta                      # direction of travel vs track tangent
delta = delta_ref + k_beta*(beta - beta_ref) - k_n*n - k_c*chi
accel = k_v * (v_ref - v)             # m/s², brake when negative
action = [clip(delta / s_max), clip(accel / a_max)]
```

- [ ] **Step 1: Write the failing tests:**

```python
import numpy as np
from src.agents.reference_driver import ReferenceDriver
from src.envs.hairpin import make_env
from src.reference import load_reference

def test_on_reference_at_start_gives_no_correction():
    env = make_env(); obs, _ = env.reset()
    a = ReferenceDriver(env, load_reference()).act(obs)
    assert a.shape == (2,) and np.all(np.abs(a) <= 1)
    assert abs(a[0]) < 0.05 and abs(a[1]) < 0.05

def test_left_of_centre_steers_right():
    env = make_env()
    # heading north at x = -2: 2 m left of the centreline (frenet_n > 0)
    obs, _ = env.reset(options={"state": [-2.0, 0.0, 0.0, 55 / 3.6, np.pi / 2, 0.0, 0.0]})
    assert ReferenceDriver(env, load_reference()).act(obs)[0] < 0
```

- [ ] **Step 2: Run** them. Expected: FAIL (module missing).

- [ ] **Step 3: Implement** `ReferenceDriver`.

- [ ] **Step 4: Run tests.** Expected: PASS.

- [ ] **Step 5: Write `run.py`**: sweep `k_beta ∈ {0.5, 1, 2, 4}`, `k_n ∈ {0, 0.05, 0.1}`, `k_c ∈ {0, 0.5, 1}`, `k_v ∈ {0.5, 1, 2}` (108 runs, deterministic, 1 episode each). Rank: finished first, then by time. Print the best 5 as `time, peak |β| and its s, min speed, exit speed` and a final line with the paper's values (9.215 s, > 50° at s ≈ 40 m, ≈ 20 km/h, 44 km/h). Plot the best run with `plot_vs_reference`.

- [ ] **Step 6: Run** `python -m experiments.exp06_reference_driver.run`. Record the output.

- [ ] **Step 7: Docs**: add the exp06 result to `docs/LEARNINGS.md` (RL findings section, short entry with numbers; if no run finished, say where the best runs left the track) and the README experiment table.

- [ ] **Step 8: Commit**: `feat: exp06 hand-written driver tracking Tavernini's manoeuvre`

### Task 5: ReferenceReward wrapper

**Files:**
- Modify: `src/envs/rewards.py` (add `ReferenceReward`)
- Modify: `src/training.py` (`train_sac(..., episode_keys=EPISODE_KEYS)`)
- Test: `tests/test_reference_reward.py`

**Interfaces:**
- Consumes: `load_reference`, `track_s`.
- Produces: `ReferenceReward(env, reference, w_v=2.0, w_beta_deg=10.0, spin_deg=100.0, v_stop=2.0, penalty=-10.0, finish_bonus=10.0)`; observation space Box(−1, 1, (34,)) = original 31 + `[2*s/finish_s - 1, v_ref/(55/3.6)*2 - 1, beta_ref/radians(90)]` (clipped); info at episode end: `ep_mean_speed`, `ep_peak_slip_deg`, `ep_progress_m`, `ep_finished`; module constant `REFERENCE_KEYS` with those four names.

Per step:

```
ds       = clip(s - s_prev, 0, 5)              # no reward for jumps (loop seam)
tracking = exp(-((v - v_ref)/w_v)^2) * exp(-((beta - beta_ref)/w_beta)^2)
reward   = ds * tracking
terminate with `penalty` if off track, v < v_stop, or |wrap(beta)| > spin_deg
add finish_bonus when info["finished"]
```

- [ ] **Step 1: Write the failing tests:**

```python
import numpy as np
from src.envs.hairpin import make_env
from src.envs.rewards import ReferenceReward
from src.reference import load_reference

def make():
    return ReferenceReward(make_env(), load_reference())

def test_obs_has_reference_features():
    env = make(); obs, _ = env.reset()
    assert obs.shape == (34,) and env.observation_space.shape == (34,)

def test_on_reference_straight_pays_about_progress():
    env = make(); env.reset()
    _, r, term, _, _ = env.step(np.array([0.0, 0.0]))
    assert not term and 1.0 < r < 1.7     # ≈ 1.5 m in 0.1 s at 55 km/h

def test_spinning_terminates_with_penalty():
    env = make()
    env.reset(options={"state": [0.0, 10.0, 0.0, 8.0, np.pi / 2 + np.radians(150), 0.0, -np.radians(150)]})
    _, r, term, _, _ = env.step(np.array([0.0, 0.0]))
    assert term and r == -10.0
```

- [ ] **Step 2: Run** them. Expected: FAIL.

- [ ] **Step 3: Implement** `ReferenceReward` and the `episode_keys` parameter (default unchanged, so exp03/exp05 keep working).

- [ ] **Step 4: Run** all tests: `python -m pytest -v`. Expected: PASS.

- [ ] **Step 5: Commit**: `feat: reward for tracking a reference manoeuvre`

### Task 6: exp07 SAC tracking the reference

**Files:**
- Create: `experiments/exp07_sac_reference/config.py`, `train.py`, `evaluate.py` (same structure as `exp05_drift_hold`)

**Interfaces:**
- Consumes: `ReferenceReward`, `REFERENCE_KEYS`, `train_sac`, `SACAgent`, `run_episode`, `plot_training`, `plot_sac_internals`, `plot_vs_reference`.
- Produces: `make_reference_env()` in `config.py`; `OUT = Path("results/exp07_sac_reference")`, `MODELS`, `LOGS`, `FIGURES`.

- [ ] **Step 1: Write** `config.py` (`make_reference_env()` = `ReferenceReward(make_env(surface="gravel", drive="rwd"), load_reference())`), `train.py` (`--steps` default 100_000, `--seed`, `--device`; calls `train_sac(..., episode_keys=REFERENCE_KEYS)`), `evaluate.py` (training and SAC-internals figures, then 5 deterministic episodes printed as in exp06 and plotted with `plot_vs_reference` to `eval_seedN.png`).

- [ ] **Step 2: Smoke run**: `python -m experiments.exp07_sac_reference.train --steps 2000 --seed 99` then `python -m experiments.exp07_sac_reference.evaluate --seed 99`. Expected: both finish without error, figures written. Delete `results/exp07_sac_reference/{models,logs}/seed99*` and the seed99 figures afterwards.

- [ ] **Step 3: Docs**: README experiment table row for exp07 and run commands.

- [ ] **Step 4: Commit**: `feat: exp07 SAC tracking Tavernini's manoeuvre`

- [ ] **Step 5: Push and open the PR** (`gh pr create`), body: what changed in the env (with the differences list), exp06 result, how to start exp07 (`python -m experiments.exp07_sac_reference.train`, ≈ 11 min for 100k steps).
