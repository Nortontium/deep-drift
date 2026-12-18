"""Hand-written baseline: follow the curve, steer away from the edges.

Uses only the drift observation (feature order of Gym-Khana's "drift"
type): 0 = v_x, 2 = heading error u, 3 = distance from centreline n
(left = +), 11-20 = curvature at 10 points ahead.
"""

import numpy as np

V_X, U, N = 0, 2, 3
CURV = slice(11, 21)


def _denorm(x, bounds):
    lo, hi = bounds
    return lo + (x + 1) / 2 * (hi - lo)


class SimpleAgent:
    def __init__(self, bounds, wheelbase=2.49, s_max=0.91, a_lat=2.5,
                 v_max=20.0, k_n=0.3, k_u=1.0, k_v=0.3):
        """bounds: the env's observation bounds (to read metres, m/s).

        a_lat: lateral acceleration the agent dares in a corner (m/s²).
        """
        self.bounds = bounds
        self.wheelbase, self.s_max = wheelbase, s_max
        self.a_lat, self.v_max = a_lat, v_max
        self.k_n, self.k_u, self.k_v = k_n, k_u, k_v

    def act(self, obs):
        b = self.bounds
        n = _denorm(obs[N], b["frenet_n"])
        u = _denorm(obs[U], b["frenet_u"])
        v = _denorm(obs[V_X], b["linear_vel_x"])
        curv = _denorm(obs[CURV], b["lookahead_curvatures"])

        # steering: follow the curve here, correct offset and heading
        delta = (np.arctan(self.wheelbase * curv[0])
                 - self.k_n * n - self.k_u * u)
        steer = delta / self.s_max

        # speed: slow enough for the tightest curve ahead
        k_max = np.abs(curv).max()
        v_target = min(self.v_max, np.sqrt(self.a_lat / max(k_max, 1e-3)))
        accel = self.k_v * (v_target - v)
        return np.clip([[steer, accel]], -1.0, 1.0).astype(np.float32)
