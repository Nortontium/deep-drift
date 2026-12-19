"""Run episodes and record what the car did."""

import numpy as np

from src.envs.base import track_s


def run_episode(env, agent):
    """One episode; returns trajectory, slip, controls and the outcome."""
    obs, _ = env.reset()
    gk = env.unwrapped
    car = gk.sim.agents[0]
    rec = {k: [] for k in ("x", "y", "s", "slip", "steer", "speed", "accel")}

    def record(accel):
        s = car.standard_state
        rec["x"].append(gk.poses_x[0])
        rec["y"].append(gk.poses_y[0])
        rec["s"].append(track_s(gk))
        rec["slip"].append(s["slip"])
        rec["steer"].append(s["delta"])
        rec["speed"].append(np.hypot(s["v_x"], s["v_y"]))
        rec["accel"].append(accel)

    record(0.0)
    ret, done = 0.0, False
    while not done:
        action = agent.act(obs)
        obs, r, terminated, truncated, info = env.step(action)
        ret += r
        done = terminated or truncated
        record(float(np.ravel(action)[1]))
    return {
        "x": np.array(rec["x"]), "y": np.array(rec["y"]),
        "s": np.array(rec["s"]),  # arc length along the centreline [m]
        "slip_deg": np.degrees(np.array(rec["slip"])),
        "steer_deg": np.degrees(np.array(rec["steer"])),
        "speed": np.array(rec["speed"]),
        "accel_cmd": np.array(rec["accel"]),  # normalised [-1, 1]
        "return": ret, "finished": info["finished"], "time": info["time"],
        "off_track": terminated and not info["finished"],
    }
