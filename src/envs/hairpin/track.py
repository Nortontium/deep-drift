"""Single 180° hairpin track as in Tavernini et al. 2013, Section 4:
radius 10 m on the centre line, 30 m straights, 10 m road width.

Gym-Khana only supports closed loops, so the track is a stadium: entry
straight, the hairpin, exit straight, and a second U-turn back to the
start. Episodes end at the end of the exit straight (``finish_s``), so
the closing turn is never driven.
"""

import numpy as np

from src.envs.track_builder import track_from_waypoints


def _arc(cx, cy, radius, phi0, phi1, ds):
    phi = np.linspace(phi0, phi1, int(abs(phi1 - phi0) * radius / ds),
                      endpoint=False)
    return np.stack([cx + radius * np.cos(phi),
                     cy + radius * np.sin(phi)], axis=1)


def _line(p0, p1, ds):
    n = int(np.hypot(*np.subtract(p1, p0)) / ds)
    t = np.linspace(0.0, 1.0, n, endpoint=False)[:, None]
    return np.asarray(p0) + t * np.subtract(p1, p0)


def hairpin_waypoints(radius=10.0, straight=30.0, ds=0.5):
    """Stadium loop: north, left U-turn (the hairpin), south, U-turn home."""
    r, L = radius, straight
    return np.concatenate([
        _line((0.0, 0.0), (0.0, L), ds),          # entry straight
        _arc(-r, L, r, 0.0, np.pi, ds),           # hairpin
        _line((-2 * r, L), (-2 * r, 0.0), ds),    # exit straight
        _arc(-r, 0.0, r, np.pi, 2 * np.pi, ds),   # closing turn
    ])


def make_hairpin_track(radius=10.0, straight=30.0, width=10.0):
    """Gym-Khana Track with the hairpin centreline and constant width.

    Returns ``(track, finish_s)``: finish_s is the arc length at the
    end of the exit straight.
    """
    pts = hairpin_waypoints(radius, straight)
    track = track_from_waypoints(pts, width, name="hairpin")
    finish_s = 2 * straight + np.pi * radius
    return track, finish_s
