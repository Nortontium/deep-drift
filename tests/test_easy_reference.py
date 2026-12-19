"""Easier version of Tavernini's manoeuvre: same pattern, milder numbers."""

import numpy as np

from src.reference import easy_reference, load_reference


def test_peak_slip_is_30_degrees():
    easy = easy_reference(load_reference())
    assert np.isclose(np.degrees(np.abs(easy.beta).max()), 30.0)


def test_corner_is_slower_and_start_unchanged():
    # less slip = less grip on gravel, so the gentler drift must be slower
    paper, easy = load_reference(), easy_reference(load_reference())
    assert np.isclose(easy.v.min(), 0.8 * paper.v.min())
    assert np.isclose(easy.v[0], paper.v[0])          # still 55 km/h
    assert np.all(easy.v <= paper.v + 1e-9)


def test_same_pattern_where_and_when():
    paper, easy = load_reference(), easy_reference(load_reference())
    assert np.argmax(np.abs(easy.beta)) == np.argmax(np.abs(paper.beta))
    assert np.argmin(easy.v) == np.argmin(paper.v)


def test_line_is_less_tight():
    paper, easy = load_reference(), easy_reference(load_reference())
    assert np.isclose(easy.line_at(40.0), 0.75 * paper.line_at(40.0))
