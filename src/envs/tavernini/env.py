"""Hairpin env on Tavernini's own car model (src/envs/tavernini/model.py)
instead of Gym-Khana's single-track drift model.

Same interface as the old env (src/envs/hairpin/env.py): actions
[steering, accel] in [-1, 1] at 10 Hz, 100 Hz physics steps, rolling
start at 55 km/h, the same track object for arc length and plots. The
unwrapped env mirrors the parts of Gym-Khana's env our wrappers read
(poses_x/y/theta, sim.agents[0].standard_state, track, timestep, step),
so CaiDrift, record_run and track_s work unchanged.

Differences to the old env, besides the physics:
  - off track by the paper's Eq. 34-35: front or rear axle more than
    half the road width from the centre line (old: Gym-Khana's car box)
  - finish by Table 3: at s = 60 + 10π m the car must be straight
    (|β|, |α| ≤ FINISH_TOL_DEG, |Ω| ≤ FINISH_TOL_RATE); crossing the
    line sideways ends the episode without a finish ("bad_finish")
Controls as in the old env: steering angle up to ±0.91 rad, at most
1 rad/s; drive/brake torque M·r·a_max·accel, drive limited to 110 kW at
the driven wheels and 45.8 m/s wheel speed (the paper gives no steering
limits; these are the old env's, so the two stay comparable).
"""

from math import radians

import gymnasium as gym
import numpy as np

from src.envs.hairpin.track import make_hairpin_track
from src.envs.tavernini.model import PARAMS, HairpinRoad, step, trim_state
from src.envs.vehicle import A_MAX, SURFACES

S_MAX = 0.91              # rad, Gym-Khana full-scale preset
STEER_RATE = 1.0          # rad/s, as tavernini_params(steer_rate=1.0)
V_MAX = 45.8              # m/s wheel speed (rev limiter), preset
KT_DRIVE = {"rwd": 1.0, "awd": 0.5, "fwd": 0.0}   # Eq. 28, rear share
FINISH_TOL_DEG = 5.0      # |β|, |α| at the finish line (paper: 0)
FINISH_TOL_RATE = radians(10.0)   # |Ω| at the finish line (paper: 0)


class _Agent:
    """What our wrappers read from Gym-Khana's ``sim.agents[0]``."""

    def __init__(self):
        self.x = None

    @property
    def standard_state(self):
        V, beta, W = self.x[0], self.x[1], self.x[2]
        return {"yaw": self.yaw, "v_x": V * np.cos(beta),
                "v_y": V * np.sin(beta), "slip": beta, "yaw_rate": W,
                "delta": self.delta}


class _Sim:
    def __init__(self):
        self.agents = [_Agent()]


class TaverniniEnv(gym.Env):
    """One ``step`` = 0.01 s of Tavernini's model (RK4, ``substeps``)."""

    def __init__(self, surface="gravel", drive="rwd", v0=55 / 3.6,
                 max_time=40.0, substeps=5, radius=10.0, straight=30.0,
                 width=10.0):
        self.params = {**PARAMS, "tyre": SURFACES[surface]}
        self.kt = KT_DRIVE[drive]
        self.road = HairpinRoad(radius, straight, width)
        self.track, self.finish_s = make_hairpin_track(radius, straight,
                                                       width)
        self.v0, self.max_time = v0, max_time
        self.timestep, self.substeps = 0.01, substeps
        self.sim = _Sim()
        self.action_space = gym.spaces.Box(-1.0, 1.0, (1, 2), np.float32)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (14,))
        self.reset()

    # --- state seen by the wrappers ------------------------------------
    def _publish(self):
        x = self.x
        px, py, yaw = self.road.pose(x[11], x[12], x[13])
        self.poses_x, self.poses_y, self.poses_theta = [px], [py], [yaw]
        car = self.sim.agents[0]
        car.x, car.yaw, car.delta = x, yaw, self.delta

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.x = trim_state(self.v0, self.params)
        self.delta, self.t = 0.0, 0.0
        self._publish()
        return self.x.copy(), {}

    def torque(self, accel):
        """Total torque normalised by Mg (the paper's gamma_t) for an
        accel command in [-1, 1]."""
        p, x = self.params, self.x
        T = accel * p["M"] * p["r"] * A_MAX
        if T > 0:
            omega = self.kt * x[3] + (1 - self.kt) * x[4]
            if omega * p["r"] >= V_MAX:
                T = 0.0
            else:                                    # Eq. 33
                T = min(T, p["P_max"] / max(omega, 1e-3))
        return T / (p["M"] * p["g"])

    def step(self, action, **kwargs):
        steer, accel = np.clip(np.ravel(action), -1.0, 1.0)
        dt = self.timestep / self.substeps
        target = float(steer) * S_MAX
        gamma = self.torque(float(accel))
        for _ in range(self.substeps):
            self.delta += np.clip(target - self.delta, -STEER_RATE * dt,
                                  STEER_RATE * dt)
            self.x = step(self.x, self.delta, gamma, dt, self.road,
                          self.params, self.kt)
        self.t += self.timestep
        self._publish()
        x, p, half = self.x, self.params, self.road.width / 2
        ss, sn, al = x[11], x[12], x[13]
        # Eq. 34-35: both axles on the road
        off = (abs(sn - p["b"] * np.sin(al)) > half
               or abs(sn + p["a"] * np.sin(al)) > half)
        info = {"off_track": bool(off), "finished": False,
                "bad_finish": False}
        if ss >= self.finish_s and not off:
            straight = (abs(np.degrees(x[1])) <= FINISH_TOL_DEG
                        and abs(np.degrees(al)) <= FINISH_TOL_DEG
                        and abs(x[2]) <= FINISH_TOL_RATE)
            info["finished"] = bool(straight)
            info["bad_finish"] = not straight
        terminated = off or ss >= self.finish_s or not np.isfinite(x).all()
        truncated = self.t >= self.max_time - 1e-9 and not terminated
        return self.x.copy(), 0.0, bool(terminated), bool(truncated), info


class PaperCarEnv(gym.Wrapper):
    """10 Hz actions on the 100 Hz physics, like the old CarEnv."""

    def __init__(self, env, action_repeat=10):
        super().__init__(env)
        self.action_repeat = action_repeat
        self.finish_s = env.finish_s
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), np.float32)
        self.t = 0.0

    def arc_length(self):
        return float(self.env.unwrapped.x[11])

    def reset(self, seed=None, options=None):
        self.t = 0.0
        return self.env.reset(seed=seed, options=options)

    def step(self, action):
        action = np.asarray(action, dtype=np.float32).reshape(1, 2)
        for _ in range(self.action_repeat):
            obs, r, terminated, truncated, info = self.env.step(action)
            self.t += self.env.unwrapped.timestep
            info["time"] = self.t
            if terminated or truncated:
                break
        return obs, r, terminated, truncated, info


def make_env(surface="gravel", drive="rwd", **kw):
    """Hairpin env on Tavernini's car model; see the module docstring."""
    return PaperCarEnv(TaverniniEnv(surface, drive, **kw))
