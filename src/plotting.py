"""Shared plot helpers."""

import matplotlib.pyplot as plt
import numpy as np


def draw_track(ax, track, finish_s):
    """Track edges and finish line, only the part up to finish_s."""
    c = track.centerline
    keep = c.ss <= finish_s
    xs, ys, yaw = c.xs[keep], c.ys[keep], c.yaws[keep]
    nx, ny = -np.sin(yaw), np.cos(yaw)
    for side, w in ((1, c.w_lefts[keep]), (-1, c.w_rights[keep])):
        ax.plot(xs + side * w * nx, ys + side * w * ny, "k", lw=1)
    ax.plot(xs, ys, "k--", lw=0.5, alpha=0.4)
    i = -1
    ax.plot([xs[i] + w[i] * nx[i], xs[i] - w[i] * nx[i]],
            [ys[i] + w[i] * ny[i], ys[i] - w[i] * ny[i]], "g", lw=2)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")


def plot_episodes(track, finish_s, episodes, path, title=""):
    """Trajectories on the track (left) and slip angle over time (right)."""
    fig, (ax_t, ax_s) = plt.subplots(1, 2, figsize=(11, 5))
    draw_track(ax_t, track, finish_s)
    for ep in episodes:
        color = "tab:green" if ep["finished"] else "tab:red"
        ax_t.plot(ep["x"], ep["y"], color=color, lw=0.8, alpha=0.6)
        t = np.linspace(0, ep["time"], len(ep["slip_deg"]))
        ax_s.plot(t, ep["slip_deg"], color=color, lw=0.8, alpha=0.6)
    ax_t.set_title("trajectories (green = finished, red = off track)")
    ax_s.set_xlabel("time [s]")
    ax_s.set_ylabel("slip angle β [°]")
    ax_s.set_title("slip angle")
    fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
