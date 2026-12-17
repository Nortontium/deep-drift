"""Build a Gym-Khana Track from centreline waypoints of a closed loop."""

import numpy as np
from gymkhana.envs.track import Track
from gymkhana.envs.track.cubic_spline import CubicSpline2D
from gymkhana.envs.track.raceline import Raceline
from gymkhana.envs.track.track import TrackSpec


def track_from_waypoints(pts, width, name, resolution=0.05, margin=10.0):
    """Closed-loop Track with constant width and an all-free map.

    Resamples the centreline every 0.1 m, as Gym-Khana does when it
    loads its own tracks (the boundary check needs ss and widths).
    """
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

    spec = TrackSpec(name=name, image=None, resolution=resolution,
                     origin=origin, negate=0, occupied_thresh=0.65,
                     free_thresh=0.196)
    return Track(spec=spec, occupancy_map=occupancy, centerline=centerline)
