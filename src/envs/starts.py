"""Start-state wrappers: begin episodes in a chosen driving situation."""

import gymnasium as gym
import numpy as np


class DriftStart(gym.Wrapper):
    """Start every episode already drifting on a left-hand circle.

    At (radius, 0), moving north along the circle; slip angle, speed and
    steering are drawn uniformly from the given ranges, yaw rate is the
    steady-circle value v / radius. Same idea as the exp04 physics check.
    """

    def __init__(self, env, radius=10.0, slip_deg=(-30.0, -20.0),
                 speed=(5.0, 7.0), steer_deg=(-10.0, 0.0)):
        super().__init__(env)
        self.radius = radius
        self.slip = np.radians(slip_deg)
        self.speed = speed
        self.steer = np.radians(steer_deg)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.np_random, _ = gym.utils.seeding.np_random(seed)
        rng = self.np_random
        beta = rng.uniform(*self.slip)
        v = rng.uniform(*self.speed)
        delta = rng.uniform(*self.steer)
        yaw = np.pi / 2 - beta            # velocity angle = yaw + β
        state = [self.radius, 0.0, delta, v, yaw, v / self.radius, beta]
        return self.env.reset(seed=seed, options={"state": state})
