"""Circular track (radius 10 m, like Tavernini's hairpin), driven
counter-clockwise, i.e. one endless left turn."""

import numpy as np

from src.envs.track_builder import track_from_waypoints


def make_circle_track(radius=10.0, width=8.0, ds=0.5):
    """Centre (0, 0); the car starts at (radius, 0) heading north."""
    n = int(2 * np.pi * radius / ds)
    phi = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
    pts = np.stack([radius * np.cos(phi), radius * np.sin(phi)], axis=1)
    return track_from_waypoints(pts, width, name="circle")
