"""Reward wrappers that replace Gym-Khana's progress reward."""

import gymnasium as gym
import numpy as np


class SlipReward(gym.Wrapper):
    """Reward for holding a target slip angle (feasibility test, Cai et al.).

    Per step: exp(-((β - β_target) / width)²) · min(v / v_ref, 1).
    The first factor is 1 at the target and ≈ 0 far from it; the speed
    factor makes it worthless to stand still (at standstill β only
    depends on the steering angle, which SAC exploited). Leaving the
    track or slowing below ``v_stop`` ends the episode with ``penalty``.

    β_target is negative for a left turn: when the rear swings out, the
    car moves to the right of where its nose points.
    """

    def __init__(self, env, target_deg=-25.0, width_deg=10.0,
                 v_ref=8.0, v_stop=2.0, penalty=-50.0, hold_tol_deg=10.0,
                 hold_v=3.0):
        super().__init__(env)
        self.target = np.radians(target_deg)
        self.width = np.radians(width_deg)
        self.v_ref, self.v_stop = v_ref, v_stop
        self.penalty = penalty
        # drift "held": β within ±hold_tol of target and v > hold_v;
        # logs the longest unbroken stretch per episode (logging only)
        self.hold_tol, self.hold_v = np.radians(hold_tol_deg), hold_v
        self._new_episode()

    def _new_episode(self):
        self.betas, self.speeds = [], []
        self.held, self.run = 0.0, 0.0

    def reset(self, **kwargs):
        self._new_episode()
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, _, terminated, truncated, info = self.env.step(action)
        s = self.env.unwrapped.sim.agents[0].standard_state
        beta = (s["slip"] + np.pi) % (2 * np.pi) - np.pi  # wrap after spins
        v = float(np.hypot(s["v_x"], s["v_y"]))
        self.betas.append(beta)
        self.speeds.append(v)

        slip_term = np.exp(-((beta - self.target) / self.width) ** 2)
        reward = float(slip_term * min(v / self.v_ref, 1.0))

        in_band = (abs(beta - self.target) < self.hold_tol
                   and v > self.hold_v)
        dt = (self.env.get_wrapper_attr("action_repeat")
              * self.env.unwrapped.timestep)
        self.run = self.run + dt if in_band else 0.0
        self.held = max(self.held, self.run)

        info["stopped"] = v < self.v_stop
        if info["stopped"]:
            terminated = True
        if terminated and not info.get("finished", False):
            reward = self.penalty
        if terminated or truncated:
            # logged per episode by SB3's Monitor (info_keywords)
            info["ep_mean_slip_deg"] = float(np.degrees(np.mean(self.betas)))
            info["ep_mean_speed"] = float(np.mean(self.speeds))
            info["ep_hold_s"] = self.held
        return obs, reward, terminated, truncated, info

