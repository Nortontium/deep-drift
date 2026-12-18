"""Vehicle and tyre parameters after Tavernini et al. 2013."""

from gymkhana.envs import GKEnv

# Magic Formula coefficients (B, C, D, E) per surface, Tavernini Table 1.
SURFACES = {
    "dry_asphalt": (6.8488, 1.4601, 1.0, -3.6121),
    "wet_asphalt": (11.415, 1.4601, 0.6, -0.20939),
    "dirt": (15.289, 1.0901, 0.6, 0.86215),
    "gravel": (1.5289, 1.0901, 0.6, -0.95084),
}

# Engine torque share on the front axle (Gym-Khana's T_se).
DRIVES = {"rwd": 0.0, "awd": 0.5, "fwd": 1.0}

MASS = 1300.0        # kg
POWER = 110e3        # W
A_MAX = 11.5         # m/s², Gym-Khana's full-scale value


def tyre_params(surface):
    """Gym-Khana PAC2002 tyre keys from Tavernini's (B, C, D, E).

    Gym-Khana derives B = K / (C * D), so stiffness K = B * C * D.
    Lateral stiffness is negative by Gym-Khana's sign convention.
    """
    B, C, D, E = SURFACES[surface]
    K = B * C * D
    return {
        "tire_p_cx1": C, "tire_p_dx1": D, "tire_p_ex1": E, "tire_p_kx1": K,
        "tire_p_cy1": C, "tire_p_dy1": D, "tire_p_ey1": E, "tire_p_ky1": -K,
        # no curve shifts: same curve for left and right, as in the paper
        "tire_p_hx1": 0.0, "tire_p_vx1": 0.0,
        "tire_p_hy1": 0.0, "tire_p_hy3": 0.0,
        "tire_p_vy1": 0.0, "tire_p_vy3": 0.0,
        # preset combined-slip shifts make the car yaw when braking or
        # accelerating in a straight line; switch them off
        "tire_r_vy1": 0.0, "tire_r_hy1": 0.0, "tire_r_by3": 0.0,
    }


def max_drive_accel(omega_f, omega_r, params, power=POWER):
    """Largest throttle command (m/s²) the engine can deliver right now.

    Gym-Khana turns throttle into wheel torque T = m * R_w * accel, no
    matter how fast the wheel spins, so a slipping wheel spins up
    forever. Engine power goes to the wheels, so T * omega <= P, where
    omega is the driven wheels' speed weighted by the torque split.
    Above v_max at the wheel (rev limiter) no torque is left.
    """
    T_se = params["T_se"]
    omega = T_se * omega_f + (1 - T_se) * omega_r
    if omega * params["R_w"] >= params["v_max"]:
        return 0.0
    return power / (params["m"] * params["R_w"] * max(omega, 1e-3))


def tavernini_params(surface="gravel", drive="rwd", steer_rate=1.0):
    """Full-size car from Tavernini on the given surface and drivetrain.

    Starts from Gym-Khana's full-scale preset; combined-slip factors
    (tire_r_*) stay at the preset values.
    """
    p = GKEnv.fullscale_vehicle_params()
    p.update({
        "m": MASS,
        "I_z": 2000.0,
        "lf": 0.96,
        "lr": 1.53,
        "h_s": 0.5,
        "h_cg": 0.5,          # Tavernini Table 2 (preset 0.56)
        "I_y_w": 1.8,         # axle inertia, Tavernini Table 2 (preset 1.7)
        # braking split k_t = 0.4 rear -> 60 % front, Tavernini Table 2
        # (preset 0.76)
        "T_sb": 0.6,
        "R_w": 0.28,
        "T_se": DRIVES[drive],
        "a_max": A_MAX,
        # constant power above v_switch: a_max * v_switch = P / m
        "v_switch": POWER / (MASS * A_MAX),
        # no reverse gear: braking stops at standstill (preset -13.9 m/s
        # lets the brake drive the car backwards)
        "v_min": 0.0,
        # preset 0.4 rad/s is too slow for counter-steering
        "sv_max": steer_rate,
        "sv_min": -steer_rate,
    })
    p.update(tyre_params(surface))
    return p
