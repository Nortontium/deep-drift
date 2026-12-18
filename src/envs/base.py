"""Shared env setup for all tracks: Gym-Khana drift model + our fixes."""

import gymnasium as gym
import numpy as np

from src.envs.vehicle import max_drive_accel, tavernini_params


def make_gk_env(track, surface="gravel", drive="rwd", width=8.0,
                max_time=40.0, render_mode=None):
    """Gym-Khana env with Tavernini's car on a full-size track."""
    env = gym.make(
        "gymkhana:gymkhana-v0",
        config={
            "map": track,
            "num_agents": 1,
            "model": "std",
            "params": tavernini_params(surface, drive),
            "timestep": 0.01,
            "max_episode_steps": int(max_time / 0.01),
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
    bounds = env.unwrapped.observation_type.bounds
    bounds["frenet_n"] = (-width / 2, width / 2)
    bounds["lookahead_widths"] = (0.0, width)
    bounds["lookahead_curvatures"] = (-0.5, 0.5)  # radius >= 2 m
    return env


def track_s(gk, seam=10.0):
    """Arc length of the car along the centreline (gk = env.unwrapped).

    The track is a closed loop, so just behind or beside the start the
    nearest centreline point can be the loop's end (s ≈ track length).
    Within ``seam`` metres of the end, s is returned as negative instead.
    """
    s, _ = gk.track.centerline.spline.calc_arclength_inaccurate(
        gk.poses_x[0], gk.poses_y[0])
    length = gk.track.centerline.spline.s[-1]
    return s - length if s > length - seam else s


class CarEnv(gym.Wrapper):
    """Rolling start, 10 Hz actions, optional finish line.

    Each step repeats the action ``action_repeat`` times, so the policy
    runs at 10 Hz on the 100 Hz physics (Fuchs et al.). Actions are a
    flat ``[steering, accel]`` in [-1, 1].
    """

    def __init__(self, env, start, v0, finish_s=None, action_repeat=10):
        super().__init__(env)
        self.start = start            # (x, y, yaw)
        self.finish_s = finish_s
        self.v0 = v0
        self.action_repeat = action_repeat
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)
        self.t = 0.0

    def arc_length(self):
        return track_s(self.env.unwrapped)

    def reset(self, seed=None, options=None):
        """Rolling start, or ``options={"state": [...]}`` to start from
        any state (x, y, steering, speed, yaw, yaw rate, slip angle)."""
        if options and "state" in options:
            state = np.array([options["state"]], dtype=float)
        else:
            x, y, yaw = self.start
            state = np.array([[x, y, 0.0, self.v0, yaw, 0.0, 0.0]])
        self.t = 0.0
        return self.env.reset(seed=seed, options={"states": state})

    def step(self, action):
        total = 0.0
        gk = self.env.unwrapped
        a_max = gk.params["a_max"]
        action = np.asarray(action, dtype=np.float32).reshape(1, 2)
        for _ in range(self.action_repeat):
            # engine power limit at the driven wheels (stops runaway spin)
            state = gk.sim.agents[0].state
            a_lim = max_drive_accel(state[7], state[8], gk.params)
            limited = action.copy()
            limited[0, 1] = min(limited[0, 1], a_lim / a_max)
            obs, r, terminated, truncated, info = self.env.step(limited)
            # Gym-Khana bug: a locked wheel can overshoot to a negative
            # speed and then never spins up again. Clamp to 0.
            state = gk.sim.agents[0].state
            state[7:9] = np.maximum(state[7:9], 0.0)
            total += r
            self.t += gk.timestep
            finished = False
            if self.finish_s is not None:
                s = self.arc_length()
                # window excludes the start, which is also the loop's end
                finished = self.finish_s <= s < self.finish_s + 10.0
            info["finished"] = finished
            info["time"] = self.t
            if terminated or truncated or finished:
                return obs, total, terminated or finished, truncated, info
        return obs, total, terminated, truncated, info
