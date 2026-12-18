"""Record a run at 100 Hz and turn it into a GIF next to a reference.

The GIF shows the car on the track with the reference line, a "ghost"
dot where the reference car is at the same time, and live panels of
speed and slip angle over arc length (reference dashed).
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Polygon

from src.envs.base import track_s
from src.plotting import draw_track

REF = "tab:green"
CAR = "tab:purple"


def _wrapper_attr(env, name, default):
    try:
        return env.get_wrapper_attr(name)
    except AttributeError:
        return default


def record_run(env, agent):
    """Play one episode. Returns (rec, steps, info):
    rec    (N, 6) per physics step: x, y, yaw, speed, slip, s
    steps  per agent step: the env's ``errors`` dict (if it has one) and
           the executed steering command
    info   last step's info, plus ``truncated`` (episode hit the time limit)
    """
    gk = env.unwrapped
    car = gk.sim.agents[0]
    rec, steps = [], []
    inner = gk.step

    def step(action, **kwargs):
        out = inner(action, **kwargs)
        if kwargs.get("skip_integration"):      # reset, not a physics step
            return out
        s = car.standard_state
        rec.append((gk.poses_x[0], gk.poses_y[0], s["yaw"],
                    np.hypot(s["v_x"], s["v_y"]), s["slip"], track_s(gk)))
        return out

    gk.step = step
    try:
        obs, _ = env.reset()
        done = False
        while not done:
            obs, _, terminated, truncated, info = env.step(agent.act(obs))
            done = terminated or truncated
            steps.append({**_wrapper_attr(env, "errors", {}),
                          "steer": float(np.ravel(_wrapper_attr(
                              env, "executed", [np.nan]))[0])})
    finally:
        del gk.step                      # back to the class method
    info["truncated"] = bool(truncated)  # time limit, not off track
    return np.array(rec), steps, info


def _outline(x, y, yaw, length=4.4, width=1.8):
    c = np.array([[length / 2, width / 2], [length / 2, -width / 2],
                  [-length / 2, -width / 2], [-length / 2, width / 2]])
    rot = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    return c @ rot.T + [x, y]


def animate_run(track, finish_s, trajectory, rec, path, title="",
                fps=25, stride=4):
    """GIF of a recorded run (``record_run``) against a ``Trajectory``."""
    tr = trajectory
    seg = np.hypot(np.diff(tr.x), np.diff(tr.y))
    t_ref = np.concatenate([[0.0], np.cumsum(
        seg / np.maximum(0.5 * (tr.v[1:] + tr.v[:-1]), 0.1))])
    beta_car = np.degrees((rec[:, 4] + np.pi) % (2 * np.pi) - np.pi)

    fig = plt.figure(figsize=(10, 6.2))
    ax = fig.add_axes([0.04, 0.08, 0.44, 0.80])
    ax_v = fig.add_axes([0.57, 0.55, 0.40, 0.33])
    ax_b = fig.add_axes([0.57, 0.10, 0.40, 0.33])
    draw_track(ax, track, finish_s)
    ax.plot(tr.x, tr.y, "--", color=REF, lw=2, label="reference line")
    ghost, = ax.plot([], [], "o", color=REF, ms=9, alpha=0.6,
                     label="reference car, same time")
    ax.legend(loc="lower center", fontsize=8)
    trail, = ax.plot([], [], color="tab:blue", lw=1, alpha=0.6)
    body = Polygon(_outline(*rec[0, :3]), color=CAR)
    ax.add_patch(body)
    nose = ax.quiver(0, 0, 0, 0, color="k", scale=1, scale_units="xy",
                     angles="xy")
    vel = ax.quiver(0, 0, 0, 0, color="tab:red", scale=1, scale_units="xy",
                    angles="xy")
    clock = ax.text(0.03, 0.97, "", transform=ax.transAxes, va="top",
                    family="monospace", fontsize=9)
    ax_v.plot(tr.s, tr.v * 3.6, "--", color=REF, lw=2, label="reference")
    ax_b.plot(tr.s, np.degrees(tr.beta), "--", color=REF, lw=2)
    for a, label in ((ax_v, "speed [km/h]"), (ax_b, "slip angle β [°]")):
        a.set_xlim(0, finish_s)
        a.set_title(label, fontsize=10)
        a.grid(alpha=0.3)
    ax_v.set_ylim(0, 60)
    ax_b.set_ylim(-130, 20)
    ax_b.set_xlabel("position along the track s [m]")
    tv, = ax_v.plot([], [], color=CAR, lw=1.5, label="car")
    tb, = ax_b.plot([], [], color=CAR, lw=1.5)
    pv, = ax_v.plot([], [], "o", color=CAR)
    pb, = ax_b.plot([], [], "o", color=CAR)
    ax_v.legend(fontsize=8, loc="lower left")
    fig.suptitle(title, fontsize=11)
    dt = 0.01

    def update(i):
        x, y, yaw, v, slip, s = rec[i]
        body.set_xy(_outline(x, y, yaw))
        trail.set_data(rec[:i + 1, 0], rec[:i + 1, 1])
        nose.set_offsets([x, y])
        nose.set_UVC(4 * np.cos(yaw), 4 * np.sin(yaw))
        vel.set_offsets([x, y])
        vel.set_UVC(4 * np.cos(yaw + slip), 4 * np.sin(yaw + slip))
        j = min(int(np.searchsorted(t_ref, i * dt)), len(tr.s) - 1)
        ghost.set_data([tr.x[j]], [tr.y[j]])
        clock.set_text(f"t {i * dt:5.2f} s")
        tv.set_data(rec[:i + 1, 5], rec[:i + 1, 3] * 3.6)
        pv.set_data([s], [v * 3.6])
        tb.set_data(rec[:i + 1, 5], beta_car[:i + 1])
        pb.set_data([s], [beta_car[i]])
        return body, trail, nose, vel, ghost, clock, tv, tb, pv, pb

    frames = list(range(0, len(rec), stride)) + [len(rec) - 1] * fps
    path.parent.mkdir(parents=True, exist_ok=True)
    FuncAnimation(fig, update, frames=frames, blit=True).save(
        path, writer=PillowWriter(fps=fps), dpi=80)
    plt.close(fig)
