"""Reward wrappers that replace Gym-Khana's progress reward."""

import gymnasium as gym
import numpy as np

from src.envs.base import track_s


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


REFERENCE_KEYS = ("ep_mean_speed", "ep_peak_slip_deg", "ep_progress_m",
                  "ep_finished")


class ReferenceReward(gym.Wrapper):
    """Reward for flying a reference manoeuvre (exp07, like Cai et al.
    with a recorded drift line).

    Per step: metres of new progress (ground beyond the furthest point
    reached so far, so circling or sliding back pays nothing twice) × how
    close speed and slip angle are to the reference at the current arc
    length,
        Δs · exp(-((v - v_ref)/w_v)²) · exp(-((β - β_ref)/w_β)²).
    Leaving the track, slowing below ``v_stop`` or spinning
    (|β| > ``spin_deg``) ends the episode with ``penalty``; reaching the
    finish adds ``finish_bonus``. The observation gets three extra
    values: progress s/finish, and the reference speed and slip there.
    """

    def __init__(self, env, reference, w_v=2.0, w_beta_deg=10.0,
                 spin_deg=100.0, v_stop=2.0, penalty=-10.0,
                 finish_bonus=10.0):
        super().__init__(env)
        self.reference = reference
        self.w_v, self.w_beta = w_v, np.radians(w_beta_deg)
        self.spin = np.radians(spin_deg)
        self.v_stop, self.penalty = v_stop, penalty
        self.finish_bonus = finish_bonus
        self.finish_s = env.get_wrapper_attr("finish_s")
        low = np.concatenate([env.observation_space.low, -np.ones(3)])
        high = np.concatenate([env.observation_space.high, np.ones(3)])
        self.observation_space = gym.spaces.Box(
            low.astype(np.float32), high.astype(np.float32))
        self._new_episode()

    def _new_episode(self):
        self.s_prev = 0.0
        self.s_best = 0.0
        self.speeds, self.peak_slip = [], 0.0

    def _s(self):
        return track_s(self.env.unwrapped)

    def _obs(self, obs, s):
        v_ref, beta_ref, _ = self.reference.at(s)
        extra = [2 * s / self.finish_s - 1, v_ref / (55 / 3.6) * 2 - 1,
                 beta_ref / np.radians(90)]
        return np.concatenate([obs, np.clip(extra, -1, 1)]).astype(
            np.float32)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._new_episode()
        self.s_prev = self.s_best = self._s()
        return self._obs(obs, self.s_prev), info

    def step(self, action):
        obs, _, terminated, truncated, info = self.env.step(action)
        st = self.env.unwrapped.sim.agents[0].standard_state
        beta = (st["slip"] + np.pi) % (2 * np.pi) - np.pi
        v = float(np.hypot(st["v_x"], st["v_y"]))
        s = self._s()
        v_ref, beta_ref, _ = self.reference.at(s)

        # only new ground counts; jumps > 5 m per step are seam artefacts
        if s - self.s_prev <= 5.0:
            ds = max(0.0, s - self.s_best)
            self.s_best = max(self.s_best, s)
        else:
            ds = 0.0
        self.s_prev = s
        tracking = (np.exp(-((v - v_ref) / self.w_v) ** 2)
                    * np.exp(-((beta - beta_ref) / self.w_beta) ** 2))
        reward = ds * float(tracking)
        self.speeds.append(v)
        self.peak_slip = max(self.peak_slip, abs(np.degrees(beta)))

        finished = info.get("finished", False)
        if v < self.v_stop or abs(beta) > self.spin:
            terminated = True
        if terminated and not finished:
            reward = self.penalty
        if finished:
            reward += self.finish_bonus
        if terminated or truncated:
            info["ep_mean_speed"] = float(np.mean(self.speeds))
            info["ep_peak_slip_deg"] = self.peak_slip
            info["ep_progress_m"] = s
            info["ep_finished"] = float(finished)
        return self._obs(obs, s), reward, terminated, truncated, info
