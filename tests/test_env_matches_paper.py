"""The env must match Tavernini et al. 2013 (Table 2, Section 4)."""

import numpy as np

from src.envs.hairpin.track import make_hairpin_track
from src.envs.vehicle import tavernini_params


def test_hairpin_matches_paper_geometry():
    track, finish_s = make_hairpin_track()
    assert np.isclose(finish_s, 60 + 10 * np.pi)
    c = track.centerline
    assert np.allclose(c.w_lefts + c.w_rights, 10.0)


def test_car_matches_paper_table2():
    p = tavernini_params("gravel", "rwd")
    assert p["T_sb"] == 0.6          # braking 60 % front (k_t = 0.4 rear)
    assert p["I_y_w"] == 1.8
    assert p["h_s"] == 0.5 and p["h_cg"] == 0.5
    assert p["m"] == 1300.0 and p["I_z"] == 2000.0
    assert (p["lf"], p["lr"], p["R_w"]) == (0.96, 1.53, 0.28)
