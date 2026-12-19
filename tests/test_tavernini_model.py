"""Tavernini et al. 2013 vehicle model (Eq. 1-25) as our own physics."""

import numpy as np
import pytest

from src.envs.tavernini.model import (
    PARAMS, HairpinRoad, derivatives, magic_formula, step, trim_state,
    tyre_friction)

V0 = 55 / 3.6
ROAD = HairpinRoad()


def run(x, delta, gamma, seconds, dt=0.002):
    for _ in range(int(round(seconds / dt))):
        x = step(x, delta, gamma, dt, ROAD)
    return x


def test_trim_state_is_steady_except_drag():
    x = trim_state(V0)
    dx = derivatives(x, 0.0, 0.0, 0.0, PARAMS, 0.0)
    # only drag decelerates: kD V^2 / M
    assert dx[0] == pytest.approx(-PARAMS["kD"] * V0**2 / PARAMS["M"])
    assert np.allclose(dx[1:11], 0.0, atol=1e-9)
    # static loads: rear a/(a+b), front b/(a+b)
    assert x[9] == pytest.approx(0.96 / 2.49)
    assert x[10] == pytest.approx(1.53 / 2.49)


def test_coasting_loses_speed_to_drag_only():
    x = run(trim_state(V0), 0.0, 0.0, 1.5)     # stays on the 30 m straight
    kD, M = PARAMS["kD"], PARAMS["M"]
    expected = 1 / (1 / V0 + kD / M * 1.5)     # dV/dt = -kD V^2 / M
    assert x[0] == pytest.approx(expected, abs=0.05)
    assert abs(x[1]) < 1e-6 and abs(x[12]) < 1e-6


def test_braking_moves_load_to_the_front_with_lag():
    x = trim_state(V0)
    x_fast = run(x, 0.0, -0.3, 0.1)
    x_slow = run(x, 0.0, -0.3, 1.0)
    # front load grows, but after 0.1 s it is far from settled (tau 0.25 s)
    assert x_slow[10] > x_fast[10] > x[10]
    assert x_slow[10] - x[10] > 2 * (x_fast[10] - x[10])
    assert x_slow[9] + x_slow[10] == pytest.approx(1.0, abs=1e-3)


def test_tyre_force_builds_up_over_relaxation_length():
    # sudden steer: after 0.25 m of travel the front force is well below
    # its value after 3 m (relaxation length 0.5 m)
    x = trim_state(V0)
    dt = 0.25 / V0
    early = run(x, 0.05, 0.0, dt, dt=dt / 20)
    late = run(x, 0.05, 0.0, 3.0 / V0, dt=dt / 20)
    assert 0 < early[6] < 0.6 * late[6]


def test_magic_formula_matches_gravel_curve():
    B, C, D, E = 1.5289, 1.0901, 0.6, -0.95084
    s = 1.0
    expected = D * np.sin(C * np.arctan(B * s - E * (B * s - np.arctan(B * s))))
    assert magic_formula(s, (B, C, D, E)) == pytest.approx(expected)
    # stiffness BCD ≈ 1 per rad (paper: "1 rad^-1")
    assert magic_formula(1e-4, (B, C, D, E)) / 1e-4 == pytest.approx(1.0, rel=0.01)


def test_combined_slip_shares_friction():
    tyre = (1.5289, 1.0901, 0.6, -0.95084)
    mu_s_pure, mu_f_pure = tyre_friction(0.2, 0.0, tyre)
    assert mu_f_pure == 0.0 and mu_s_pure > 0
    mu_s, mu_f = tyre_friction(0.2, -0.3, tyre)
    assert 0 < mu_s < mu_s_pure                 # lateral slip eats into it
    assert mu_f < 0                             # same sign as lambda
    assert np.hypot(mu_s, mu_f) <= 0.6 + 1e-9


def test_left_steer_turns_left_and_is_mirror_symmetric():
    left = run(trim_state(V0), 0.1, 0.0, 1.0)
    right = run(trim_state(V0), -0.1, 0.0, 1.0)
    assert left[2] > 0 and left[12] > 0         # yaw rate, lateral position
    assert np.allclose(left[[0, 3, 4, 9, 10, 11]], right[[0, 3, 4, 9, 10, 11]])
    assert np.allclose(left[[1, 2, 5, 6, 12, 13]], -right[[1, 2, 5, 6, 12, 13]])


def test_wheel_never_spins_backwards_under_braking():
    x = run(trim_state(5.0), 0.0, -1.0, 2.0)
    assert x[3] >= 0 and x[4] >= 0
    assert x[0] < 5.0


def test_road_pose_follows_hairpin():
    # entry straight goes north from (0, 0); n > 0 is left (west)
    assert np.allclose(ROAD.pose(10.0, 2.0, 0.0), (-2.0, 10.0, np.pi / 2))
    # apex of the hairpin: centre (-10, 30), radius 10
    x, y, yaw = ROAD.pose(30 + 5 * np.pi, 0.0, 0.0)
    assert np.allclose((x, y, yaw), (-10.0, 40.0, np.pi))
    # exit straight goes south along x = -20
    x, y, yaw = ROAD.pose(60 + 10 * np.pi, 0.0, 0.0)
    assert np.allclose((x, y), (-20.0, 0.0)) and np.isclose(yaw, 1.5 * np.pi)
    assert ROAD.curvature(10.0) == 0 and ROAD.curvature(40.0) == 0.1


def test_curvilinear_coordinates_follow_the_curve():
    # car at the centre of the curve, driving tangent at constant speed
    # with the yaw rate of the bend: alpha and n stay ~0
    x = trim_state(10.0)
    x[11] = 31.0
    x[2] = 10.0 / 10.0
    dx = derivatives(x, 0.0, 0.0, 0.0, PARAMS, ROAD.curvature(x[11]))
    assert dx[11] == pytest.approx(10.0)
    assert dx[12] == pytest.approx(0.0, abs=1e-12)
    assert dx[13] == pytest.approx(0.0, abs=1e-12)
