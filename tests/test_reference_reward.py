"""Reward for flying the reference manoeuvre (exp07)."""

import numpy as np

from src.envs.hairpin import make_env
from src.envs.rewards import ReferenceReward
from src.reference import load_reference


def make():
    return ReferenceReward(make_env(), load_reference())


def test_obs_has_reference_features():
    env = make()
    obs, _ = env.reset()
    assert obs.shape == (34,) and env.observation_space.shape == (34,)


def test_on_reference_straight_pays_about_progress():
    env = make()
    env.reset()
    _, r, term, _, _ = env.step(np.array([0.0, 0.0]))
    assert not term and 1.0 < r < 1.7     # ≈ 1.5 m in 0.1 s at 55 km/h


def test_spinning_terminates_with_penalty():
    env = make()
    beta = -np.radians(150)
    env.reset(options={"state": [0.0, 10.0, 0.0, 8.0, np.pi / 2 - beta,
                                 0.0, beta]})
    _, r, term, _, _ = env.step(np.array([0.0, 0.0]))
    assert term and r == -10.0


def test_backward_jump_in_s_pays_nothing():
    env = make()
    env.reset()
    env.s_prev = env.s_best = 80.0   # car was far ahead (e.g. a seam jump)
    _, r, _, _, _ = env.step(np.array([0.0, 0.0]))
    assert r <= 0.0


def test_ground_covered_twice_pays_once():
    env = make()
    env.reset()
    env.s_best = 10.0   # car already got to s = 10 m earlier, slid back
    _, r, term, _, _ = env.step(np.array([0.0, 0.0]))   # 0 -> 1.5 m again
    assert not term and r == 0.0
