"""Reference manoeuvre: speed, slip and steering over arc length.

The CSV keeps the paper's units and signs. ``Reference`` converts to
ours: m/s, radians, and β and δ negated (in the paper a left-turn drift
has β > 0 and steering into the turn δ < 0; in Gym-Khana it is the
other way round).
"""

from pathlib import Path

import numpy as np

DEFAULT_PATH = Path(__file__).with_name("tavernini_gravel_rwd.csv")
LINE_PATH = Path(__file__).with_name("tavernini_gravel_rwd_line.csv")


class Reference:
    def __init__(self, s, v, beta, delta, line_s=None, line_n=None):
        self.s, self.v, self.beta, self.delta = s, v, beta, delta
        # driving line: lateral offset n [m] from the centreline, left +
        self.line_s = s if line_s is None else line_s
        self.n = np.zeros_like(s) if line_n is None else line_n

    def line_at(self, s):
        """Lateral offset of the driving line at arc length s (left +)."""
        return float(np.interp(s, self.line_s, self.n))

    def at(self, s):
        """(v [m/s], β [rad], δ [rad]) at arc length s; clamped at the ends."""
        return tuple(float(np.interp(s, self.s, y))
                     for y in (self.v, self.beta, self.delta))


def load_reference(path=DEFAULT_PATH, line_path=LINE_PATH):
    s, v_kmh, beta_deg, delta_deg = np.loadtxt(
        path, delimiter=",", comments="#", skiprows=4, unpack=True)
    line_s, line_n = np.loadtxt(line_path, delimiter=",", comments="#",
                                skiprows=4, unpack=True)
    return Reference(s, v_kmh / 3.6, -np.radians(beta_deg),
                     -np.radians(delta_deg), line_s, line_n)


def easy_reference(paper, peak_slip_deg=30.0, min_speed_kmh=25.0,
                   line_scale=0.75):
    """A milder version of the paper's manoeuvre, same pattern.

    Slip and steering are scaled so the peak slip is ``peak_slip_deg``
    (Tavernini's Fig. 1 rally driver: 25°, Cai et al.: 23-29°); speed is
    mapped linearly so the slowest point is ``min_speed_kmh`` (Fig. 1
    driver: 26 km/h) while the entry speed stays; the line keeps its
    shape but cuts ``line_scale`` as far inside.
    """
    k_slip = np.radians(peak_slip_deg) / np.abs(paper.beta).max()
    v0, v_min = paper.v.max(), paper.v.min()
    v_new_min = min_speed_kmh / 3.6
    v = v_new_min + (paper.v - v_min) * (v0 - v_new_min) / (v0 - v_min)
    return Reference(paper.s, v, paper.beta * k_slip, paper.delta * k_slip,
                     paper.line_s, paper.n * line_scale)
