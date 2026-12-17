"""Circle environment: endless left turn, no finish, ends after max_time."""

import numpy as np

from src.envs.base import CarEnv, make_gk_env
from src.envs.circle.track import make_circle_track


def make_env(surface="gravel", drive="rwd", radius=10.0, width=8.0,
             v0=8.0, max_time=20.0, render_mode=None):
    """Circle env with Tavernini's car; actions normalised to [-1, 1].

    v0 = 8 m/s is about the grip limit on gravel: sqrt(0.6 * g * 10).
    """
    track = make_circle_track(radius, width)
    env = make_gk_env(track, surface, drive, width=width,
                      max_time=max_time, render_mode=render_mode)
    return CarEnv(env, start=(radius, 0.0, np.pi / 2), v0=v0)
