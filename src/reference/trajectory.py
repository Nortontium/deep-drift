"""Reference trajectory in world coordinates (Cai et al. 2020 style).

Turns the reference (speed, slip and driving line over arc length s)
into dense points with position, direction of travel (course), heading
and body-frame velocities, so a car can be compared with it anywhere.
Our signs: velocity angle = heading + β, so heading = course − β.
"""

import numpy as np


class Trajectory:
    def __init__(self, reference, centerline, ds=0.5, end=None):
        end = reference.s[-1] if end is None else end
        self.ds = ds
        s = np.arange(0.0, end + ds / 2, ds)
        yaw_c = np.interp(s, centerline.ss, np.unwrap(centerline.yaws))
        n = np.array([reference.line_at(si) for si in s])
        self.s = s
        self.x = np.interp(s, centerline.ss, centerline.xs) - n * np.sin(yaw_c)
        self.y = np.interp(s, centerline.ss, centerline.ys) + n * np.cos(yaw_c)
        self.course = np.unwrap(np.arctan2(np.gradient(self.y),
                                           np.gradient(self.x)))
        ref = np.array([reference.at(si) for si in s])
        self.v, self.beta = ref[:, 0], ref[:, 1]
        self.heading = self.course - self.beta
        self.vx = self.v * np.cos(self.beta)
        self.vy = self.v * np.sin(self.beta)

    def nearest(self, x, y, hint=None, window=20.0):
        """Index of the closest point; with ``hint`` only within ±window m
        of arc length around it (the straights are only 20 m apart)."""
        if hint is None:
            lo, hi = 0, len(self.s)
        else:
            w = int(window / self.ds)
            lo, hi = max(0, hint - w), min(len(self.s), hint + w + 1)
        d = (self.x[lo:hi] - x) ** 2 + (self.y[lo:hi] - y) ** 2
        return lo + int(np.argmin(d))

    def ahead(self, i, n=10, spacing=3.0):
        """(x, y, β) of the next n points, ``spacing`` metres apart."""
        idx = np.minimum(i + np.arange(1, n + 1) * int(round(spacing / self.ds)),
                         len(self.s) - 1)
        return np.stack([self.x[idx], self.y[idx], self.beta[idx]], axis=1)
