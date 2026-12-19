"""Tavernini et al. 2013, Sec. 2.1: the car model behind the paper's
minimum-time manoeuvres, as our own physics.

14 states (Eq. 26), in this order:
    V, beta, Omega, omega_R, omega_F, f_R, f_F, s_R, s_F, n_R, n_F,
    s_s, s_n, alpha
V absolute speed, beta drift (slip) angle, Omega yaw rate, omega wheel
spin, f/s lateral/longitudinal tyre forces and n vertical loads (all
normalised by the weight Mg), s_s/s_n/alpha arc length, lateral offset
(left positive) and heading relative to the centre line.

What Gym-Khana's single-track drift model (the old env) does not have:
  - air drag (Eq. 1, 2)
  - suspension lag: loads follow the load transfer with tau_N (Eq. 8, 9)
  - tyre relaxation: forces build up over sigma_r of travel (Eq. 19-22)
  - combined slip by the similarity method (Eq. 14-16)
  - the curvilinear road coordinates (Eq. 23-25)

Signs: y and n to the left, positive yaw rate turns left (the paper's
equations are written this way; only its figures are mirrored).
"""

from math import atan, cos, hypot, pi, sin

import numpy as np

# Tavernini Table 2
PARAMS = {
    "g": 9.81, "M": 1300.0, "IG": 2000.0, "h": 0.50,
    "a": 0.96,            # CoM to front axle
    "b": 1.53,            # CoM to rear axle
    "IM": 1.8,            # axle inertia
    "r": 0.28,            # wheel radius
    "kD": 0.2107,         # drag, 1/2 rho Cx A
    "sigma_r": 0.50,      # tyre relaxation length
    "tau_N": 0.25,        # suspension time lag
    "kt_brake": 0.4,      # braking torque share on the rear axle
    "P_max": 110e3,
    # Table 1, tyre 4 (gravel); same curve for both directions
    "tyre": (1.5289, 1.0901, 0.6, -0.95084),
}

# below this (m/s) slips and relaxation use EPS instead of the
# longitudinal speed, so a car at 90° drift or standstill stays finite
EPS = 0.5


def magic_formula(sigma, tyre):
    B, C, D, E = tyre
    Bs = B * sigma
    return D * sin(C * atan(Bs - E * (Bs - atan(Bs))))


def tyre_friction(kappa, tan_lambda, tyre):
    """Eq. 14-16: (mu_s, mu_f) from practical slips by the similarity
    method. ``tan_lambda`` is tan of the lateral slip (sign included)."""
    one_k = max(1.0 + kappa, 1e-3)           # locked wheel: kappa = -1
    sx, sy = kappa / one_k, tan_lambda / one_k
    sigma = hypot(sx, sy)
    if sigma < 1e-12:
        return 0.0, 0.0
    mu = magic_formula(sigma, tyre) / sigma
    return sx * mu, sy * mu


def derivatives(x, delta, gamma_R, gamma_F, p, K):
    """Right-hand side of Eq. 1-5, 8-9, 19-25. ``gamma`` are the axle
    torques normalised by Mg (metres), ``K`` the road curvature at s_s."""
    V, be, W, wR, wF, fR, fF, sR, sF, nR, nF, ss, sn, al = x
    g, M, a, b, h, r = p["g"], p["M"], p["a"], p["b"], p["h"], p["r"]
    kD, L = p["kD"], p["a"] + p["b"]
    Vr = max(V, EPS)
    cb, sb = cos(be), sin(be)
    cd, sd = cos(delta), sin(delta)
    cdb, sdb = cos(delta - be), sin(delta - be)

    # Eq. 1-3
    dV = g * (sF * cdb - fF * sdb + sR * cb + fR * sb) - kD * V * V * cb**3 / M
    dbe = (-W + g / Vr * (sF * sdb + fF * cdb - sR * sb + fR * cb)
           + kD * V * sb * cb * cb / M)
    dW = M * g / p["IG"] * (a * (fF * cd + sF * sd) - b * fR)
    # Eq. 4-5
    dwR = (gamma_R - r * sR) * M * g / p["IM"]
    dwF = (gamma_F - r * sF) * M * g / p["IM"]
    # Eq. 6-9
    X = sF * cd - fF * sd + sR
    dnR = (a / L + h * X / L - nR) / p["tau_N"]
    dnF = (b / L - h * X / L - nF) / p["tau_N"]
    # Eq. 10-13: practical slips
    uR = max(V * cb, EPS)
    uF = max(V * cos(be - delta) + W * a * sd, EPS)
    kR = (wR * r - V * cb) / uR
    kF = (wF * r - (V * cos(be - delta) + W * a * sd)) / uF
    tlR = -(V * sb - W * b) / uR                    # tan(lambda_R)
    tlF = -(V * sin(be - delta) + W * a * cd) / uF  # tan(lambda_F)
    # Eq. 14-18
    musR, mufR = tyre_friction(kR, tlR, p["tyre"])
    musF, mufF = tyre_friction(kF, tlF, p["tyre"])
    # Eq. 19-22: relaxation over sigma_r of travel
    rate = uR / p["sigma_r"]
    dfR, dfF = rate * (nR * mufR - fR), rate * (nF * mufF - fF)
    dsR, dsF = rate * (nR * musR - sR), rate * (nF * musF - sF)
    # Eq. 23-25
    c = V * cos(al + be) / (1.0 - sn * K)
    return np.array([dV, dbe, dW, dwR, dwF, dfR, dfF, dsR, dsF, dnR, dnF,
                     c, V * sin(al + be), W - K * c])


def step(x, delta, gamma_t, dt, road, p=PARAMS, kt_drive=1.0):
    """One RK4 step. ``gamma_t`` is the total torque normalised by Mg,
    split by Eq. 28: ``kt_drive`` (1 = RWD) when driving, kt_brake when
    braking. Brakes cannot spin a wheel backwards."""
    kt = kt_drive if gamma_t >= 0 else p["kt_brake"]
    gR, gF = kt * gamma_t, (1.0 - kt) * gamma_t
    K = road.curvature(x[11])

    def f(y):
        return derivatives(y, delta, gR, gF, p, K)

    k1 = f(x)
    k2 = f(x + 0.5 * dt * k1)
    k3 = f(x + 0.5 * dt * k2)
    k4 = f(x + dt * k3)
    x = x + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    x[3] = max(x[3], 0.0)
    x[4] = max(x[4], 0.0)
    return x


def trim_state(V, p=PARAMS):
    """Table 3 start: straight on the centre line, free-rolling wheels,
    no tyre forces, static loads."""
    L = p["a"] + p["b"]
    x = np.zeros(14)
    x[0] = V
    x[3] = x[4] = V / p["r"]
    x[9], x[10] = p["a"] / L, p["b"] / L
    return x


class HairpinRoad:
    """Tavernini Sec. 4: straight, 180° left turn of radius R, straight.
    Our hairpin track: entry northwards from (0, 0), centre of the turn
    at (-R, straight), exit southwards along x = -2R."""

    def __init__(self, radius=10.0, straight=30.0, width=10.0):
        self.R, self.L, self.width = radius, straight, width
        self.finish_s = 2 * straight + pi * radius

    def curvature(self, s):
        return 1.0 / self.R if self.L <= s < self.L + pi * self.R else 0.0

    def pose(self, s, n, alpha):
        """(x, y, yaw) of a point at arc length s, offset n (left
        positive), heading alpha relative to the centre line."""
        R, L = self.R, self.L
        if s < L:
            xc, yc, th = 0.0, s, pi / 2
        elif s < L + pi * R:
            phi = (s - L) / R
            xc, yc, th = -R + R * cos(phi), L + R * sin(phi), pi / 2 + phi
        else:
            xc, yc, th = -2 * R, L - (s - L - pi * R), 1.5 * pi
        return xc - n * sin(th), yc + n * cos(th), th + alpha
