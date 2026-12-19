"""Cai et al. 2020 ("High-speed autonomous drifting with deep RL"),
adapted to Tavernini's hairpin.

The car follows a reference trajectory (src/reference/trajectory.py).
State, reward and action smoothing follow Cai Sec. III-B; where our
problem differs, the code says so (see also docs/LEARNINGS.md):

- brake allowed (Cai: throttle 0.6-1), the manoeuvre brakes 55 -> 14 km/h
- speed factor capped at the reference speed, plus a speed-error term
  (Cai: factor v, unbounded), so going faster than the reference in the
  corner does not pay
- "halve below 6 m/s" -> below half the reference speed (the reference
  itself drops to 4 m/s)
- weights 40/40/20 scaled to 0.4/0.4/0.2 (+0.2 for speed)
- speed="progress" (exp08): Cai's factor v replaced by the metres gained
  along the road this step, no cap and no speed-error term: it pays for
  time, not for matching the reference speed
- reference points ahead every 3 m (Cai does not give the spacing)
- the episode ends when the car leaves the 10 m road (Cai: 15 m from
  the line), at the finish or after 40 s
- it also ends when the slip angle passes 90° (a spin): run 1 without
  this learned a 360° pirouette at the apex at 12 km/h, which Cai's
  reward pays for at low speed (Cai's cars were never that slow)
"""

import gymnasium as gym
import numpy as np

from src.envs.base import track_s

# Cai Eq. (1), (5), (6)
K_VFG = 0.1                      # vector field guidance gain, 1/m
PSI_INF = np.radians(90.0)       # max. deviation from the reference heading
K1_EY = 0.5                      # r_ey = exp(-k1 |e_y|)
K2_ANGLE = 0.1                   # per degree, r = exp(-k2 |x|)
K1_SMOOTH = np.array([0.1, 0.3])  # a = K1 a_net + K2 a_prev
K2_SMOOTH = np.array([0.9, 0.7])
STEER_LIMIT = 0.8
# reward weights (Cai: 40, 40, 20) and ours for the speed error
W_EY, W_EPSI, W_EBETA, W_EV = 0.4, 0.4, 0.2, 0.2
K_EV = 0.5                       # r_ev = exp(-k |v - v_ref|), per m/s

REWARD_KEYS = ("ep_mean_speed", "ep_peak_slip_deg", "ep_progress_m",
               "ep_finished", "ep_cte_m", "ep_spun")


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def angle_reward(x_deg):
    """Cai Eq. (6): 1 at zero error, negative beyond ±90°."""
    x = float(x_deg)
    if abs(x) < 90.0:
        return float(np.exp(-K2_ANGLE * abs(x)))
    return float(-np.exp(-K2_ANGLE * (180.0 - abs(x))))


def cai_reward(e_y, e_psi_deg, e_beta_deg, v, v_ref, speed="capped"):
    """Cai Eq. (7).

    speed="capped" (our default): factor min(v, v_ref) plus a speed-error
    term, so going faster than the reference does not pay.
    speed="cai": Cai's original, factor v uncapped, no speed term.
    speed="progress": use progress_reward instead.
    """
    parts = (W_EY * np.exp(-K1_EY * abs(e_y))
             + W_EPSI * angle_reward(e_psi_deg)
             + W_EBETA * angle_reward(e_beta_deg))
    if speed == "capped":
        parts += W_EV * np.exp(-K_EV * abs(v - v_ref))
        r = min(v, v_ref) * parts
    else:
        r = v * parts
    if v < 0.5 * v_ref:
        r *= 0.5
    return float(r)


def progress_reward(e_y, e_psi_deg, e_beta_deg, gained, v=None,
                    v_ref=None):
    """exp08: metres gained along the road, scaled by how well the car
    follows the line (Cai's three tracking terms, weights sum to 1).
    With ``v``/``v_ref`` (run 2) a one-sided speed term joins them: it
    drops when the car is slower than the reference, never when faster
    (a floor, not a ceiling)."""
    parts = (W_EY * np.exp(-K1_EY * abs(e_y))
             + W_EPSI * angle_reward(e_psi_deg)
             + W_EBETA * angle_reward(e_beta_deg))
    total = W_EY + W_EPSI + W_EBETA
    if v is not None:
        parts += W_EV * np.exp(-K_EV * max(0.0, v_ref - v))
        total += W_EV
    return float(gained * parts / total)


class CaiDrift(gym.Wrapper):
    """Hairpin env -> Cai's 42-value state, smoothed actions and reward."""

    def __init__(self, env, trajectory, spin_limit_deg=90.0, speed="capped",
                 crash_penalty=None, finish_bonus=0.0, time_bonus=None):
        """crash_penalty: reward when the episode ends off track or in a
        spin (None = keep the normal reward, as in Cai). finish_bonus:
        added when the car reaches the finish. time_bonus: (t_ref,
        per_second), adds per_second for every second under t_ref at
        the finish (exp08 run 2)."""
        super().__init__(env)
        self.tr = trajectory
        self.speed = speed
        self.crash_penalty, self.finish_bonus = crash_penalty, finish_bonus
        self.time_bonus = time_bonus
        self.spin_limit = np.radians(spin_limit_deg)
        self.dt = (env.get_wrapper_attr("action_repeat")
                   * env.unwrapped.timestep)
        self.observation_space = gym.spaces.Box(-1.0, 1.0, (42,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)
        self._new_episode()

    def _new_episode(self):
        self.executed = np.zeros(2)
        self.idx = None
        self.prev = None
        self.errors = {}
        self.speeds, self.cte, self.peak_slip = [], [], 0.0
        self.s_prev = None

    # --- state -----------------------------------------------------------
    def _measure(self):
        gk = self.env.unwrapped
        st = gk.sim.agents[0].standard_state
        x, y, yaw = gk.poses_x[0], gk.poses_y[0], gk.poses_theta[0]
        beta = _wrap(st["slip"])
        vx, vy = st["v_x"], st["v_y"]
        v = float(np.hypot(vx, vy))
        tr = self.tr
        i = tr.nearest(x, y, hint=self.idx)
        self.idx = i
        chi = tr.course[i]
        # cross-track error, left of the line positive
        e_y = -np.sin(chi) * (x - tr.x[i]) + np.cos(chi) * (y - tr.y[i])
        psi_ref = tr.heading[i]
        # Cai Eq. (1): steer back towards the line (left of it -> right)
        psi_d = psi_ref - PSI_INF * (2 / np.pi) * np.arctan(K_VFG * e_y)
        e = {"e_y": e_y, "e_psi": _wrap(psi_d - yaw),
             "e_beta": _wrap(beta - tr.beta[i]),
             "e_vx": vx - tr.vx[i], "e_vy": vy - tr.vy[i]}
        rates = ({k: 0.0 for k in e} if self.prev is None else
                 {k: (e[k] - self.prev[k]) / self.dt for k in e})
        self.prev = e
        self.errors = {**e, "psi_d": psi_d, "psi_ref": psi_ref,
                       "v": v, "v_ref": tr.v[i], "beta": beta}
        # reference points ahead in the car's frame
        pts = tr.ahead(i)
        dx, dy = pts[:, 0] - x, pts[:, 1] - y
        c, s = np.cos(yaw), np.sin(yaw)
        # 40 m scale: the furthest point is 30 m ahead, so it is not clipped
        ahead = np.stack([(c * dx + s * dy) / 40.0, (-s * dx + c * dy) / 40.0,
                          pts[:, 2] / np.pi], axis=1).ravel()
        obs = np.concatenate([
            self.executed,
            [e["e_y"] / 5.0, rates["e_y"] / 10.0,
             e["e_psi"] / np.pi, rates["e_psi"] / np.pi,
             e["e_beta"] / np.pi, rates["e_beta"] / np.pi,
             e["e_vx"] / 10.0, rates["e_vx"] / 10.0,
             e["e_vy"] / 10.0, rates["e_vy"] / 10.0],
            ahead])
        return np.clip(obs, -1.0, 1.0).astype(np.float32)

    # --- gym API ---------------------------------------------------------
    def reset(self, **kwargs):
        _, info = self.env.reset(**kwargs)
        self._new_episode()
        self.s_prev = self.env.get_wrapper_attr("arc_length")()
        return self._measure(), info

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=float).ravel(), -1.0, 1.0)
        a[0] *= STEER_LIMIT
        self.executed = K1_SMOOTH * a + K2_SMOOTH * self.executed
        _, _, terminated, truncated, info = self.env.step(
            self.executed.astype(np.float32))
        obs = self._measure()
        e = self.errors
        if self.speed in ("progress", "progress_floor"):
            s_now = self.env.get_wrapper_attr("arc_length")()
            floor = self.speed == "progress_floor"
            reward = progress_reward(e["e_y"], np.degrees(e["e_psi"]),
                                     np.degrees(e["e_beta"]),
                                     s_now - self.s_prev,
                                     e["v"] if floor else None, e["v_ref"])
            self.s_prev = s_now
        else:
            reward = cai_reward(e["e_y"], np.degrees(e["e_psi"]),
                                np.degrees(e["e_beta"]), e["v"], e["v_ref"],
                                speed=self.speed)
        self.speeds.append(e["v"])
        self.cte.append(abs(e["e_y"]))
        self.peak_slip = max(self.peak_slip, abs(np.degrees(e["beta"])))
        info["spun"] = abs(e["beta"]) > self.spin_limit
        terminated = terminated or info["spun"]
        finished = info.get("finished", False)
        if terminated and not finished and self.crash_penalty is not None:
            reward = float(self.crash_penalty)
        if finished:
            reward += self.finish_bonus
            if self.time_bonus is not None:
                t_ref, per_s = self.time_bonus
                reward += per_s * max(0.0, t_ref - info["time"])
        if terminated or truncated:
            info["ep_mean_speed"] = float(np.mean(self.speeds))
            info["ep_peak_slip_deg"] = self.peak_slip
            info["ep_progress_m"] = float(track_s(self.env.unwrapped))
            info["ep_finished"] = float(info.get("finished", False))
            info["ep_cte_m"] = float(np.mean(self.cte))
            info["ep_spun"] = float(info["spun"])
        return obs, reward, terminated, truncated, info
