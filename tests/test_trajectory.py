"""Reference trajectory: Tavernini's line, speed and slip in world coordinates."""

import numpy as np

from src.envs.hairpin.track import make_hairpin_track
from src.reference import load_reference
from src.reference.trajectory import Trajectory


def make():
    track, _ = make_hairpin_track()
    return Trajectory(load_reference(), track.centerline)


def test_line_runs_on_the_inside_at_the_apex():
    assert abs(load_reference().line_at(40.0) - 3.6) < 0.4


def test_starts_on_the_start_line_heading_north():
    tr = make()
    assert np.hypot(tr.x[0], tr.y[0]) < 0.1
    assert np.isclose(tr.heading[0], np.pi / 2, atol=0.02)


def test_apex_point_is_offset_towards_the_inside():
    tr, ref = make(), load_reference()
    i = int(np.argmin(np.abs(tr.s - 40.0)))
    r = np.hypot(tr.x[i] + 10.0, tr.y[i] - 30.0)
    assert abs(r - (10.0 - ref.line_at(40.0))) < 0.1


def test_heading_is_course_minus_slip():
    tr = make()
    i = int(np.argmin(np.abs(tr.s - 40.0)))
    assert np.isclose(tr.heading[i], tr.course[i] - tr.beta[i])


def test_nearest_with_hint_stays_on_the_exit_straight():
    tr = make()
    i_exit = int(np.argmin(np.abs(tr.s - 80.0)))
    # a point between the straights, nearer to the entry straight
    j = tr.nearest(-8.0, 10.0, hint=i_exit)
    assert tr.s[j] > 60.0


def test_paper_speed_along_the_line_takes_about_9_5_s():
    tr = make()
    seg = np.hypot(np.diff(tr.x), np.diff(tr.y))
    t = np.sum(seg / (0.5 * (tr.v[1:] + tr.v[:-1])))
    assert abs(t - 9.5) < 0.3


def test_ahead_returns_ten_points_three_metres_apart():
    tr = make()
    pts = tr.ahead(0)
    assert pts.shape == (10, 3)
    assert np.isclose(pts[0, 1], 3.0, atol=0.2)   # 3 m up the entry straight
