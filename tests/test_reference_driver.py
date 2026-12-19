"""Hand-written driver that follows the reference manoeuvre."""

import numpy as np

from src.agents.reference_driver import ReferenceDriver
from src.envs.hairpin import make_env
from src.reference import load_reference


def test_on_reference_at_start_gives_no_correction():
    env = make_env()
    obs, _ = env.reset()
    a = ReferenceDriver(env, load_reference()).act(obs)
    assert a.shape == (2,) and np.all(np.abs(a) <= 1)
    assert abs(a[0]) < 0.05 and abs(a[1]) < 0.05


def test_left_of_centre_steers_right():
    env = make_env()
    # heading north at x = -2: 2 m left of the centreline (frenet_n > 0)
    obs, _ = env.reset(options={"state": [-2.0, 0.0, 0.0, 55 / 3.6,
                                          np.pi / 2, 0.0, 0.0]})
    assert ReferenceDriver(env, load_reference()).act(obs)[0] < 0
