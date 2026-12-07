"""Single 180° hairpin track after Tavernini et al. 2013 (radius 10 m).

Gym-Khana only supports closed loops, so the track is a stadium: entry
straight, the hairpin, exit straight, and a second U-turn back to the
start. Episodes end at the end of the exit straight (``finish_s``), so
the closing turn is never driven.
"""

import numpy as np
from gymkhana.envs.track import Track
from gymkhana.envs.track.cubic_spline import CubicSpline2D
from gymkhana.envs.track.raceline import Raceline
from gymkhana.envs.track.track import TrackSpec


def _arc(cx, cy, radius, phi0, phi1, ds):
    phi = np.linspace(phi0, phi1, int(abs(phi1 - phi0) * radius / ds),
                      endpoint=False)
    return np.stack([cx + radius * np.cos(phi),
                     cy + radius * np.sin(phi)], axis=1)


def _line(p0, p1, ds):
    n = int(np.hypot(*np.subtract(p1, p0)) / ds)
    t = np.linspace(0.0, 1.0, n, endpoint=False)[:, None]
    return np.asarray(p0) + t * np.subtract(p1, p0)


def hairpin_waypoints(radius=10.0, straight=20.0, ds=0.5):
    """Stadium loop: north, left U-turn (the hairpin), south, U-turn home."""
    r, L = radius, straight
    return np.concatenate([
        _line((0.0, 0.0), (0.0, L), ds),          # entry straight
        _arc(-r, L, r, 0.0, np.pi, ds),           # hairpin
        _line((-2 * r, L), (-2 * r, 0.0), ds),    # exit straight
        _arc(-r, 0.0, r, np.pi, 2 * np.pi, ds),   # closing turn
    ])


def make_hairpin_track(radius=10.0, straight=20.0, width=8.0,
                       resolution=0.05, margin=10.0):
    """Gym-Khana Track with the hairpin centreline and constant width.

    Returns ``(track, finish_s)``: finish_s is the arc length at the
    end of the exit straight.
    """
    pts = hairpin_waypoints(radius, straight)
    spline = CubicSpline2D(x=pts[:, 0], y=pts[:, 1])

    ss = np.arange(0.0, spline.s[-1], 0.1)
    xy = np.array([spline.calc_position(s) for s in ss])
    half = np.full_like(ss, width / 2)
    centerline = Raceline(
        ss=ss, xs=xy[:, 0], ys=xy[:, 1],
        psis=np.array([spline.calc_yaw(s) for s in ss]),
        kappas=np.array([spline.calc_curvature(s) for s in ss]),
        velxs=np.zeros_like(ss), accxs=np.zeros_like(ss),
        spline=spline, w_lefts=half, w_rights=half,
    )

    # Occupancy map is only used by the lidar; leave it all free.
    origin = (xy[:, 0].min() - margin, xy[:, 1].min() - margin, 0.0)
    rows = int((np.ptp(xy[:, 1]) + 2 * margin) / resolution)
    cols = int((np.ptp(xy[:, 0]) + 2 * margin) / resolution)
    occupancy = np.full((rows, cols), 255.0, dtype=np.float32)

    spec = TrackSpec(name="hairpin", image=None, resolution=resolution,
                     origin=origin, negate=0, occupied_thresh=0.65,
                     free_thresh=0.196)
    track = Track(spec=spec, occupancy_map=occupancy, centerline=centerline)
    finish_s = 2 * straight + np.pi * radius
    return track, finish_s
