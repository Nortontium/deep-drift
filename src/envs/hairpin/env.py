"""Hairpin environment: rolling start at 55 km/h, ends after the curve."""

import numpy as np

from src.envs.base import CarEnv, make_gk_env
from src.envs.hairpin.track import make_hairpin_track


def make_env(surface="gravel", drive="rwd", render_mode=None, **track_kw):
    """Hairpin env with Tavernini's car; actions normalised to [-1, 1]."""
    track, finish_s = make_hairpin_track(**track_kw)
    env = make_gk_env(track, surface, drive,
                      width=track_kw.get("width", 10.0),
                      render_mode=render_mode)
    return CarEnv(env, start=(0.0, 0.0, np.pi / 2), v0=55 / 3.6,
                  finish_s=finish_s)
