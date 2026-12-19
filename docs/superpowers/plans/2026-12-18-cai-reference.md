# Cai Reference Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace exp07 with Cai et al.'s trajectory-following SAC setup, adapted to Tavernini's hairpin.

**Architecture:** `src/reference/` gains the paper's driving line and a `Trajectory` (dense reference points with position, heading and velocities). A new wrapper `src/envs/cai.py` turns the hairpin env into Cai's state, action smoothing and reward. `src/training.py` gets network/batch options. exp07 is rewritten; the old `ReferenceReward` is removed. `src/animate.py` makes the evaluation GIF.

**Tech Stack:** Python 3.12, gymkhana 1.2.0, gymnasium 0.29, stable-baselines3, matplotlib (Pillow writer), pytest.

**Spec:** `docs/superpowers/specs/2026-12-18-cai-reference-design.md`

## Global Constraints

- Venv `~/.venvs/deep-drift/bin/python`, run from the worktree root.
- Our signs: steering > 0 = left; drift on the left hairpin has β < 0; lateral offset n > 0 = left of the centreline. Velocity angle = yaw + β, so heading ψ = χ − β.
- Hairpin geometry from `make_hairpin_track()` (30 m straights, R 10 m, finish 10π + 60 m).
- Cai constants: k = 0.1, ψ∞ = 90°, k₁ = 0.5, k₂ = 0.1/deg, K₁ = diag(0.1, 0.3), K₂ = diag(0.9, 0.7), steering limit 0.8, policy [512, 256], Q [256, 256], batch 512.
- Only smoke training (≤ 2,000 steps) during implementation.

## Review Focus

1. Sign of e_y and the VFG term: left of the line must give a heading target to the right. Test in Task 2.
2. Heading reference while drifting: on the reference with ψ = χ_ref − β_ref, e_ψ must be ≈ 0. Test in Task 2.
3. Overspeed must not pay more than reference speed. Test in Task 2.
4. Action smoothing must use the previously executed action and reset each episode. Test in Task 2.
5. Nearest-point search must not jump back across the hairpin (straights are 20 m apart; search a window around the last index). Test in Task 1.

---

### Task 1: Driving line and reference trajectory

**Files:** Create `src/reference/tavernini_gravel_rwd_line.csv`, `src/reference/trajectory.py`; modify `src/reference/__init__.py`; test `tests/test_trajectory.py`.

**Interfaces:**
- `Reference.n` (array, m, left +) and `Reference.line_at(s) -> float`; `load_reference()` also reads the line CSV.
- `Trajectory(reference, centerline, ds=0.5)` with arrays `s, x, y, course, heading, v, beta, vx, vy`; `nearest(x, y, hint=None) -> int` (searches ±20 m around `hint` when given); `ahead(i, n=10, spacing=3.0) -> np.ndarray (n, 3)` of (x, y, beta).

- [ ] Line CSV: s every 1 m, n from Fig. 9's map (orange+green pixels, calibrated on the track edges, median per 1 m, 5 m moving average); header states method and ±1 m.
- [ ] Tests: `load_reference().line_at(40)` ≈ 3.6 ± 0.4; trajectory at s = 0 is (0, 0), heading π/2; distance of the s = 40 point from (−10, 30) ≈ 10 − line_at(40); `nearest` with hint on the exit straight never returns an entry-straight index; travelling the trajectory at v takes 9.5 ± 0.3 s.
- [ ] Implement, run tests, commit `feat: paper's driving line and reference trajectory`.

### Task 2: Cai wrapper

**Files:** Create `src/envs/cai.py`; test `tests/test_cai.py`.

**Interfaces:** `CaiDrift(env, trajectory, speed_term=True)`; observation Box (42,); action Box(−1, 1, (2,)); `REWARD_KEYS = ("ep_mean_speed", "ep_peak_slip_deg", "ep_progress_m", "ep_finished", "ep_cte_m")`; module functions `angle_reward(x_deg) -> float` (Cai f(x)) and `cai_reward(e_y, e_psi, e_beta, v, v_ref) -> float`.

- [ ] Tests: `angle_reward(0) == 1`, `angle_reward(120) < 0`, symmetric; `cai_reward` with v = 1.5·v_ref ≤ value at v = v_ref; halving below 0.5·v_ref; obs shape 42 after reset; at the start (on the reference) |e_y| < 0.3 m and |e_ψ| < 3°; placed 2 m left of the line, obs e_y > 0 and the VFG target heading is right of the reference heading; first step with action [1, 0] executes steering 0.1 × 0.8 (normalised), and smoothing state resets on `reset`.
- [ ] Implement (errors from `Trajectory.nearest` with hint; derivatives as difference per 0.1 s; obs scaled to about [−1, 1] and clipped); run tests; commit `feat: Cai et al. drift wrapper adapted to the hairpin`.

### Task 3: Training options, exp07 rewrite, removal of ReferenceReward

**Files:** modify `src/training.py` (`policy_kwargs=None, batch_size=256`); replace `experiments/exp07_sac_reference/` with `experiments/exp07_cai_reference/{config,train,evaluate}.py`; remove `ReferenceReward`, `REFERENCE_KEYS` and `tests/test_reference_reward.py`; create `src/animate.py` (`animate_run(env, rec, reference_trajectory, path, title)` and `record_run(env, agent) -> (rec, info)`).

- [ ] `train.py`: default `--steps 300000`, `policy_kwargs=dict(net_arch=dict(pi=[512, 256], qf=[256, 256]))`, `batch_size=512`, `episode_keys=REWARD_KEYS`.
- [ ] `evaluate.py`: training + SAC-internals figures; each checkpoint and the final model driven once; print Cai metrics (C.T.E., H.A.E., max/avg km/h, time or "off at s", SMOS = rolling std of steering over 1 s, max slip) next to the paper; `plot_vs_reference`; GIF of the final model via `animate_run`.
- [ ] Smoke: train 2,000 steps seed 99, evaluate seed 99 → no errors, GIF written; delete seed-99 artefacts.
- [ ] Docs: README rows/commands, LEARNINGS (deviations list from the spec), commit `feat: exp07 Cai et al. reference tracking replaces speed/slip reward`.
