"""Hairpin environment: Gym-Khana drift model, rolling start, finish line."""

import gymnasium as gym
import numpy as np

from src.envs.hairpin.track import make_hairpin_track
from src.envs.vehicle import max_drive_accel, tavernini_params


class HairpinEnv(gym.Wrapper):
    """Starts the car rolling, ends the episode after the hairpin.

    Each step repeats the action ``action_repeat`` times, so the policy
    runs at 10 Hz on the 100 Hz physics (Fuchs et al.).
    """

    def __init__(self, env, finish_s, v0=55 / 3.6, action_repeat=10):
        super().__init__(env)
        self.finish_s = finish_s
        self.v0 = v0
        self.action_repeat = action_repeat
        self.t = 0.0

    def arc_length(self):
        gk = self.env.unwrapped
        s, _ = gk.track.centerline.spline.calc_arclength_inaccurate(
            gk.poses_x[0], gk.poses_y[0])
        return s

    def reset(self, **kwargs):
        # state: x, y, steering, speed, yaw (north), yaw rate, slip angle
        state = np.array([[0.0, 0.0, 0.0, self.v0, np.pi / 2, 0.0, 0.0]])
        self.t = 0.0
        return self.env.reset(options={"states": state})

    def step(self, action):
        total = 0.0
        gk = self.env.unwrapped
        a_max = gk.params["a_max"]
        for _ in range(self.action_repeat):
            # engine power limit at the driven wheels (stops runaway spin)
            state = gk.sim.agents[0].state
            a_lim = max_drive_accel(state[7], state[8], gk.params)
            limited = np.array(action, dtype=np.float32).copy()
            limited[..., 1] = np.minimum(limited[..., 1], a_lim / a_max)
            obs, r, terminated, truncated, info = self.env.step(limited)
            # Gym-Khana bug: a locked wheel can overshoot to a negative
            # speed and then never spins up again. Clamp to 0.
            state = self.env.unwrapped.sim.agents[0].state
            state[7:9] = np.maximum(state[7:9], 0.0)
            total += r
            self.t += self.env.unwrapped.timestep
            s = self.arc_length()
            # window excludes the start, which is also the loop's end
            finished = self.finish_s <= s < self.finish_s + 10.0
            info["finished"] = finished
            info["time"] = self.t
            if terminated or truncated or finished:
                return obs, total, terminated or finished, truncated, info
        return obs, total, terminated, truncated, info


def make_env(surface="gravel", drive="rwd", render_mode=None, **track_kw):
    """Hairpin env with Tavernini's car; actions normalised to [-1, 1]."""
    track, finish_s = make_hairpin_track(**track_kw)
    env = gym.make(
        "gymkhana:gymkhana-v0",
        config={
            "map": track,
            "num_agents": 1,
            "model": "std",
            "params": tavernini_params(surface, drive),
            "timestep": 0.01,
            "control_input": ["accl", "steering_angle"],
            "observation_config": {"type": "drift"},
            "reset_config": {"type": None},
            # 10 curvature points 3 m apart = 30 m ahead (default 3 m)
            "lookahead_n_points": 10,
            "lookahead_ds": 3.0,
        },
        render_mode=render_mode,
    )
    # Gym-Khana's bounds are for 1:10 tracks (width max 2.2 m, so
    # frenet_n would clip at ±1.1 m). Fit them to full-size tracks.
    width = track_kw.get("width", 8.0)
    bounds = env.unwrapped.observation_type.bounds
    bounds["frenet_n"] = (-width / 2, width / 2)
    bounds["lookahead_widths"] = (0.0, width)
    bounds["lookahead_curvatures"] = (-0.5, 0.5)  # radius >= 2 m
    return HairpinEnv(env, finish_s)
