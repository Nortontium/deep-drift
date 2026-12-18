"""Reference profile read off Tavernini Fig. 9 (RWD, gravel)."""

import numpy as np

from src.reference import load_reference


def test_units_and_signs():
    ref = load_reference()
    v, beta, delta = ref.at(40.0)
    assert np.isclose(v, 21 / 3.6)
    assert np.isclose(beta, -np.radians(53))     # ours = -paper
    assert np.isclose(delta, -np.radians(16))    # counter-steer = right


def test_interpolates_between_points():
    v, _, _ = load_reference().at(42.5)
    assert np.isclose(v, 19 / 3.6)


def test_clamps_outside_range():
    ref = load_reference()
    assert np.isclose(ref.at(-5.0)[0], 55 / 3.6)
    assert np.isclose(ref.at(500.0)[0], 44 / 3.6)
    assert not np.isnan(ref.at(500.0)).any()
