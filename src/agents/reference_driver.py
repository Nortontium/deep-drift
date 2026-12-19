"""Hand-written driver that tries to fly a reference manoeuvre.

At the car's current arc length s it looks up the reference speed, slip
angle and steering (Tavernini Fig. 9) and adds feedback:

    δ = δ_ref + k_beta·(β − β_ref) − k_n·n − k_c·χ
    a = k_v·(v_ref − v)

n is the distance from the centreline (left = +), χ = u + β the angle
between the direction of travel and the track. Reads the true state
(β, v) from the simulator, like the exp04 controller.
"""

import numpy as np

from src.agents.simple_agent import N, U, _denorm
from src.envs.base import track_s


class ReferenceDriver:
    def __init__(self, env, reference, k_beta=2.0, k_n=0.05, k_c=0.5,
                 k_v=1.0):
        self.gk = env.unwrapped
        self.reference = reference
        self.k_beta, self.k_n, self.k_c, self.k_v = k_beta, k_n, k_c, k_v

    def act(self, obs):
        gk = self.gk
        b = gk.observation_type.bounds
        state = gk.sim.agents[0].standard_state
        beta = state["slip"]
        v = np.hypot(state["v_x"], state["v_y"])
        n = _denorm(obs[N], b["frenet_n"])
        u = _denorm(obs[U], b["frenet_u"])

        v_ref, beta_ref, delta_ref = self.reference.at(track_s(gk))
        chi = u + beta
        delta = (delta_ref + self.k_beta * (beta - beta_ref)
                 - self.k_n * n - self.k_c * chi)
        accel = self.k_v * (v_ref - v)
        return np.clip([delta / gk.params["s_max"],
                        accel / gk.params["a_max"]], -1.0, 1.0)
