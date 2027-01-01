"""exp09: the plan's main agent (docs/CONTEXT.md, step 3): progress
reward only, no reference line, no drift target."""

import numpy as np
import pytest

from src.envs.speed_only import CRASH_PENALTY, SpeedOnly
from src.envs.tavernini.env import make_env


def make():
    return SpeedOnly(make_env())


def test_observation_knows_road_and_car_but_no_reference():
    env = make()
    obs, _ = env.reset()
    assert obs.shape == env.observation_space.shape == (33,)
    assert np.isfinite(obs).all() and np.abs(obs).max() <= 1.0
    # the 10 road points ahead start straight ahead of the car (x > 0, y ≈ 0)
    pts = obs[-20:].reshape(10, 2)
    assert (pts[:, 0] > 0).all() and np.allclose(pts[:3, 1], 0.0, atol=1e-6)
    # ... and bend to the left once they reach into the hairpin (30 m on)
    env.unwrapped.x[11] = 10.0
    obs, *_ = env.step(np.zeros(2))
    assert obs[-1] > 0.05


def test_reward_is_metres_gained_along_the_road():
    env = make()
    env.reset()
    s0 = env.get_wrapper_attr("arc_length")()
    _, r, *_ = env.step(np.zeros(2))
    assert r == pytest.approx(env.get_wrapper_attr("arc_length")() - s0)
    # no line to follow: 3 m off the centre line pays the same
    env.reset()
    env.unwrapped.x[12] = 3.0
    _, r_off, *_ = env.step(np.zeros(2))
    assert r_off == pytest.approx(r, rel=0.01)


def test_leaving_the_road_costs_50():
    env = make()
    env.reset()
    env.unwrapped.x[12] = 4.99                  # at the left edge
    env.unwrapped.x[13] = np.radians(30.0)      # heading off the road
    for _ in range(10):
        _, r, term, _, info = env.step(np.zeros(2))
        if term:
            break
    assert term and info["off_track"] and r == CRASH_PENALTY == -50.0


def test_no_slip_or_finish_terms():
    env = make()
    env.reset()
    env.unwrapped.x[1] = np.radians(120.0)      # spun: not an episode end
    _, r, term, _, _ = env.step(np.zeros(2))
    assert not term
    env.reset()
    gk = env.unwrapped
    gk.x[11] = gk.finish_s - 0.05
    env.s_prev = gk.x[11]               # teleported, not driven
    _, r, term, _, info = env.step(np.zeros(2))
    assert term and info["finished"] and r < 2.0   # progress only


def test_exp09_env_and_folder():
    from experiments.exp09_speed_only.config import make_exp09_env, paths
    env = make_exp09_env()
    assert isinstance(env, SpeedOnly)
    assert type(env.unwrapped).__name__ == "TaverniniEnv"
    assert paths()["models"].parts[-2] == "exp09_speed_only"
