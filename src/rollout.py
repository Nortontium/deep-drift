"""Run episodes and record what the car did."""

import numpy as np


def run_episode(env, agent):
    """One episode; returns positions, slip angles and the outcome."""
    obs, _ = env.reset()
    gk = env.unwrapped
    xs, ys, slips = [gk.poses_x[0]], [gk.poses_y[0]], [0.0]
    ret, done = 0.0, False
    while not done:
        obs, r, terminated, truncated, info = env.step(agent.act(obs))
        ret += r
        done = terminated or truncated
        xs.append(gk.poses_x[0])
        ys.append(gk.poses_y[0])
        slips.append(gk.sim.agents[0].standard_state["slip"])
    return {
        "x": np.array(xs), "y": np.array(ys),
        "slip_deg": np.degrees(np.array(slips)),
        "return": ret, "finished": info["finished"], "time": info["time"],
    }
