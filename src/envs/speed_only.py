"""The plan's main agent (docs/CONTEXT.md, Sec. 6 and step 3) on
Tavernini's car model: rewarded only for progress, no reference line,
no slip or drift term.

Observation (33 values, scaled to about [-1, 1]), what a driver feels
and sees:
    speed, slip angle, yaw rate, rear/front wheel surface speed,
    steering angle, last action (2), lateral offset and heading relative
    to the road, distance to the left/right road edge, distance to the
    finish, and 10 centre-line points ahead (every 3 m, car frame), which
    carry the curvature ahead.
Reward: metres gained along the centre line per step; -50 and the end
of the episode for leaving the road. The episode also ends at the
finish (straight or not) and after 40 s. No action smoothing, no spin
limit (the plan adds smoothing only if the steering jitters).
"""

import gymnasium as gym
import numpy as np

CRASH_PENALTY = -50.0
AHEAD_N, AHEAD_SPACING = 10, 3.0


class SpeedOnly(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        self.observation_space = gym.spaces.Box(-1.0, 1.0, (33,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)
        self.last = np.zeros(2)
        self.s_prev = 0.0
        self.errors = {}

    def _obs(self):
        gk = self.env.unwrapped
        x, p, road = gk.x, gk.params, gk.road
        V, beta, W, wR, wF = x[:5]
        s, n, alpha = x[11], x[12], x[13]
        half = road.width / 2
        px, py, yaw = gk.poses_x[0], gk.poses_y[0], gk.poses_theta[0]
        ahead = [road.pose(s + AHEAD_SPACING * (i + 1), 0.0, 0.0)[:2]
                 for i in range(AHEAD_N)]
        dx = np.array([a[0] for a in ahead]) - px
        dy = np.array([a[1] for a in ahead]) - py
        c, si = np.cos(yaw), np.sin(yaw)
        pts = np.stack([(c * dx + si * dy) / 40.0,
                        (-si * dx + c * dy) / 40.0], axis=1).ravel()
        car = [V / 30.0, beta / np.pi, W / 3.0,
               wR * p["r"] / 30.0, wF * p["r"] / 30.0, gk.delta / 0.91,
               *self.last, n / half, alpha / np.pi,
               (half - n) / (2 * half), (half + n) / (2 * half),
               (gk.finish_s - s) / 100.0]
        # for record_run's metrics: offset and heading from the centre line
        self.errors = {"e_y": n, "e_psi": alpha}
        return np.clip(np.concatenate([car, pts]), -1.0, 1.0).astype(np.float32)

    def reset(self, **kwargs):
        _, info = self.env.reset(**kwargs)
        self.last = np.zeros(2)
        self.s_prev = self.env.get_wrapper_attr("arc_length")()
        self.speeds, self.peak_slip = [], 0.0
        return self._obs(), info

    @property
    def executed(self):
        return self.last

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=float).ravel(), -1.0, 1.0)
        self.last = a
        _, _, terminated, truncated, info = self.env.step(a.astype(np.float32))
        s_now = self.env.get_wrapper_attr("arc_length")()
        reward = s_now - self.s_prev
        self.s_prev = s_now
        if info.get("off_track"):
            reward = CRASH_PENALTY
        x = self.env.unwrapped.x
        beta = (x[1] + np.pi) % (2 * np.pi) - np.pi
        self.speeds.append(x[0])
        self.peak_slip = max(self.peak_slip, abs(np.degrees(beta)))
        info["spun"] = False            # not an episode end here
        if terminated or truncated:     # same keys as CaiDrift (REWARD_KEYS)
            info.update(ep_mean_speed=float(np.mean(self.speeds)),
                        ep_peak_slip_deg=self.peak_slip,
                        ep_progress_m=float(s_now),
                        ep_finished=float(info.get("finished", False)),
                        ep_cte_m=float(abs(x[12])), ep_spun=0.0)
        return self._obs(), float(reward), terminated, truncated, info
