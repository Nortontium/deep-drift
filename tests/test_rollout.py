"""Rollouts record the car's position along the track."""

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


def test_track_s_near_start_is_not_loop_end():
    import numpy as np
    from src.envs.base import track_s
    env = make_env()
    # 2 m left of the start: nearest centreline point is on the loop's seam
    env.reset(options={"state": [-2.0, 0.0, 0.0, 15.0, np.pi / 2, 0.0, 0.0]})
    assert abs(track_s(env.unwrapped)) < 1.0


def test_record_run_logs_physics_steps_and_restores_env():
    from src.animate import record_run
    env = make_env()
    rec, steps, info = record_run(env, RandomAgent(env.action_space, seed=0))
    assert rec.shape[1] == 6
    # 100 Hz physics, 10 Hz agent; the last step may end early
    assert 10 * (len(steps) - 1) < len(rec) <= 10 * len(steps)
    assert "step" not in vars(env.unwrapped)    # patch removed again


def test_record_run_reports_time_limit_separately():
    import gymnasium as gym
    from src.animate import record_run

    class TimeLimitNow(gym.Wrapper):     # first step hits the time limit
        def step(self, action):
            obs, r, term, _, info = self.env.step(action)
            return obs, r, term, True, info

    env = TimeLimitNow(make_env())
    _, _, info = record_run(env, RandomAgent(env.action_space, seed=0))
    assert info["truncated"] and not info["finished"]
