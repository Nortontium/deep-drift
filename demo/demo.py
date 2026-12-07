"""Gym-Khana demo: watch a car with the single-track drift model drive the Spielberg track.

A simple pure-pursuit controller follows the raceline (no RL yet). Drivetrain, grip and speed
can be changed from the command line, so you can see how the car slides when grip is low
or when you push it faster than the raceline speed.

    python demo.py                              # RWD, full grip, raceline speed
    python demo.py --grip 0.6 --speed 1.3       # less grip, 30% faster -> sliding
    python demo.py --drive fwd --grip 0.6 --speed 1.3
"""
import argparse

import gymnasium as gym
import numpy as np
from gymkhana.envs import GKEnv

DRIVE = {"rwd": 0.0, "awd": 0.5, "fwd": 1.0}  # T_se = share of engine torque sent to the front axle

parser = argparse.ArgumentParser()
parser.add_argument("--drive", choices=DRIVE, default="rwd")
parser.add_argument("--grip", type=float, default=1.0, help="scales the tyres' peak friction (1.0 = default)")
parser.add_argument("--speed", type=float, default=1.0, help="multiplies the raceline target speed")
parser.add_argument("--accel", type=float, default=3.0, help="max acceleration/braking of the controller in m/s^2")
parser.add_argument("--seconds", type=float, default=60.0)
parser.add_argument("--no-render", action="store_true", help="no window, only console output")
parser.add_argument("--save-frame", help="run headless and save one frame as PNG instead of opening a window")
args = parser.parse_args()

# 1/10-scale car tuned by the package author for oversteer, matching the 1/10-scale F1TENTH tracks
params = GKEnv.f1tenth_std_drift_bias_params()
params["T_se"] = DRIVE[args.drive]
params["tire_p_dx1"] *= args.grip
params["tire_p_dy1"] *= args.grip

env = gym.make(
    "gymkhana:gymkhana-v0",
    config={
        "map": "Spielberg",
        "num_agents": 1,
        "model": "std",
        "params": params,
        "timestep": 0.01,
        "control_input": ["accl", "steering_angle"],
        "normalize_act": False,  # actions in real units: [steering angle in rad, acceleration in m/s^2]
        "observation_config": {"type": "drift"},
        "reset_config": {"type": "rl_grid_static"},
    },
    render_mode=None if args.no_render else "rgb_array" if args.save_frame else "human",
)
gk = env.unwrapped
line = gk.track.raceline
wheelbase = params["lf"] + params["lr"]
if gk.renderer is not None:  # camera follows the car instead of showing the whole map
    gk.renderer.active_map_renderer, gk.renderer.follow_agent_flag, gk.renderer.agent_to_follow = "car", True, 0


def reset():
    """Start on the raceline already rolling at 3 m/s: the STD model barely pulls away from standstill."""
    yaw = np.arctan2(line.ys[1] - line.ys[0], line.xs[1] - line.xs[0])
    return env.reset(options={"states": np.array([[line.xs[0], line.ys[0], 0.0, 3.0, yaw, 0.0, 0.0]])})


obs, info = reset()


def pure_pursuit(s):
    """Steer towards a point on the raceline ahead of the car, track the raceline speed."""
    x, y, yaw, v = s["x"], s["y"], s["yaw"], np.hypot(s["v_x"], s["v_y"])
    i = np.argmin((line.xs - x) ** 2 + (line.ys - y) ** 2)
    lookahead = 0.8 + 0.25 * v
    j = i
    while np.hypot(line.xs[j] - x, line.ys[j] - y) < lookahead:
        j = (j + 1) % line.n
    alpha = np.arctan2(line.ys[j] - y, line.xs[j] - x) - yaw
    steer = np.arctan2(2 * wheelbase * np.sin(alpha), lookahead)
    accel = 3.0 * (args.speed * line.vxs[i] - v)
    return np.array([[np.clip(steer, -params["s_max"], params["s_max"]),
                      np.clip(accel, -args.accel, args.accel)]])


ret, max_slip = 0.0, 0.0
for k in range(int(args.seconds / gk.timestep)):
    s = gk.sim.agents[0].standard_state
    obs, r, terminated, truncated, info = env.step(pure_pursuit(s))
    ret += r
    slip = abs(np.degrees(s["slip"]))
    max_slip = max(max_slip, slip)
    if k % 50 == 0:
        print(f"t={k * gk.timestep:5.1f}s  speed={np.hypot(s['v_x'], s['v_y']):5.2f} m/s  "
              f"slip angle={slip:5.1f}°  reward so far={ret:7.1f}")
    if args.save_frame:
        if k == 300:
            from PIL import Image
            Image.fromarray(env.render()).save(args.save_frame)
            break
    elif not args.no_render:
        env.render()
    if terminated or truncated:
        print("Episode ended (left the track or finished). Resetting.")
        obs, info = reset()

print(f"max slip angle: {max_slip:.1f}°")
env.close()
