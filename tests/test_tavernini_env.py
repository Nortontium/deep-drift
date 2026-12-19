"""Hairpin env on Tavernini's car model, and its fit with our wrappers."""

import numpy as np
import pytest

from src.envs.base import track_s
from src.envs.cai import CaiDrift
from src.envs.tavernini.env import make_env
from src.reference import load_reference
from src.reference.trajectory import Trajectory


def drive(env, action, steps):
    env.reset()
    for _ in range(steps):
        out = env.step(action)
        if out[2] or out[3]:
            return out
    return out


def test_rolling_start_matches_paper_table3():
    env = make_env()
    env.reset()
    gk = env.unwrapped
    st = gk.sim.agents[0].standard_state
    assert np.hypot(st["v_x"], st["v_y"]) == pytest.approx(55 / 3.6)
    assert (gk.poses_x[0], gk.poses_y[0]) == (0.0, 0.0)
    assert gk.poses_theta[0] == pytest.approx(np.pi / 2)
    assert env.get_wrapper_attr("finish_s") == pytest.approx(60 + 10 * np.pi)


def test_straight_ahead_leaves_the_road_in_the_hairpin():
    env = make_env()
    _, _, terminated, _, info = drive(env, [0.0, 0.0], 100)
    assert terminated and info["off_track"] and not info["finished"]
    # the road bends at 30 m; straight on, the outer edge comes soon after
    assert 30 < env.arc_length() < 45


def test_full_throttle_is_power_limited():
    env = make_env()
    env.reset()
    gk = env.unwrapped
    # 110 kW at 55 km/h: P / (M g omega) is the most torque allowed
    p, omega = gk.params, gk.x[3]
    assert gk.torque(1.0) == pytest.approx(p["P_max"] / omega / (p["M"] * p["g"]))
    assert -gk.torque(-1.0) > gk.torque(1.0) > 0   # brakes not power limited


def test_steering_is_rate_limited():
    env = make_env()
    env.reset()
    env.step([1.0, 0.0])            # 0.1 s at 1 rad/s
    assert env.unwrapped.delta == pytest.approx(0.1, abs=1e-6)


def test_arc_length_matches_track_projection():
    env = make_env()
    env.reset()
    for _ in range(5):
        env.step([0.0, 0.3])
    assert env.arc_length() == pytest.approx(track_s(env.unwrapped), abs=0.3)


def test_sideways_finish_is_not_a_finish():
    env = make_env()
    env.reset()
    gk = env.unwrapped
    gk.x[11] = gk.finish_s - 0.05         # just before the line, drifting
    gk.x[1] = np.radians(20.0)
    _, _, terminated, _, info = env.step([0.0, 0.0])
    assert terminated and info["bad_finish"] and not info["finished"]
    env.reset()
    gk.x[11] = gk.finish_s - 0.05         # straight: a finish
    _, _, terminated, _, info = env.step([0.0, 0.0])
    assert terminated and info["finished"]


def test_cai_wrapper_runs_on_new_physics():
    env = make_env()
    tr = Trajectory(load_reference(), env.unwrapped.track.centerline)
    cai = CaiDrift(env, tr)
    obs, _ = cai.reset()
    assert obs.shape == (42,)
    obs, r, *_ = cai.step(np.zeros(2))
    assert np.isfinite(obs).all() and r > 0
