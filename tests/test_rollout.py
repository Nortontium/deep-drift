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
