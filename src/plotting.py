"""Shared plot helpers."""

import matplotlib.pyplot as plt
import numpy as np


def draw_track(ax, track, finish_s=None):
    """Track edges; with finish_s only up to there, plus a finish line."""
    c = track.centerline
    keep = c.ss <= finish_s if finish_s is not None else slice(None)
    xs, ys, yaw = c.xs[keep], c.ys[keep], c.yaws[keep]
    nx, ny = -np.sin(yaw), np.cos(yaw)
    for side, w in ((1, c.w_lefts[keep]), (-1, c.w_rights[keep])):
        ax.plot(xs + side * w * nx, ys + side * w * ny, "k", lw=1)
    ax.plot(xs, ys, "k--", lw=0.5, alpha=0.4)
    if finish_s is not None:
        i = -1
        ax.plot([xs[i] + w[i] * nx[i], xs[i] - w[i] * nx[i]],
                [ys[i] + w[i] * ny[i], ys[i] - w[i] * ny[i]], "g", lw=2)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")


def plot_episodes(track, finish_s, episodes, path, title="",
                  slip_target=None):
    """Trajectories on the track (left) and slip angle over time (right)."""
    fig, (ax_t, ax_s) = plt.subplots(1, 2, figsize=(11, 5))
    draw_track(ax_t, track, finish_s)
    for ep in episodes:
        color = "tab:red" if ep["off_track"] else "tab:green"
        ax_t.plot(ep["x"], ep["y"], color=color, lw=0.8, alpha=0.6)
        t = np.linspace(0, ep["time"], len(ep["slip_deg"]))
        ax_s.plot(t, ep["slip_deg"], color=color, lw=0.8, alpha=0.6)
    if slip_target is not None:
        ax_s.axhline(slip_target, color="k", ls="--", lw=0.8,
                     label="target")
        ax_s.legend()
    ax_t.set_title("trajectories (red = off track or stopped)")
    ax_s.set_xlabel("time [s]")
    ax_s.set_ylabel("slip angle β [°]")
    ax_s.set_title("slip angle")
    fig.suptitle(title)
    _save(fig, path)


def _raw_and_smooth(ax, x, y, window, color="tab:blue"):
    ax.plot(x, y, color=color, lw=0.5, alpha=0.3)
    if len(y) >= window:
        smooth = np.convolve(y, np.ones(window) / window, "valid")
        ax.plot(x[window - 1:], smooth, color=color,
                label=f"mean of {window}")


def _read_csv(path, skip_header=0):
    """CSV with header row -> dict of float arrays (empty cells = nan)."""
    data = np.genfromtxt(path, delimiter=",", names=True,
                         skip_header=skip_header, dtype=float)
    return {k: np.atleast_1d(data[k]) for k in data.dtype.names}


def plot_training(monitor_csv, path, title="", slip_target=None,
                  dt=0.1, window=20):
    """Per episode over training (SB3 Monitor log): return, time on
    track, and whichever of mean slip, drift hold time, mean speed
    were logged."""
    d = _read_csv(monitor_csv, skip_header=1)  # line 1 is a JSON comment
    d["time"] = d["l"] * dt
    steps = np.cumsum(d["l"])
    panels = [(k, label, c) for k, label, c in (
        ("r", "episode return", "tab:blue"),
        ("time", "time on track [s]", "tab:orange"),
        ("ep_mean_slip_deg", "mean slip angle β [°]", "tab:purple"),
        ("ep_hold_s", "drift held [s]", "tab:red"),
        ("ep_mean_speed", "mean speed [m/s]", "tab:green"),
    ) if k in d]
    fig, axes = plt.subplots(len(panels), 1, figsize=(8, 2.6 * len(panels)),
                             sharex=True)
    for ax, (key, label, color) in zip(axes, panels):
        _raw_and_smooth(ax, steps, d[key], window, color)
        ax.set_ylabel(label)
        if key == "ep_mean_slip_deg" and slip_target is not None:
            ax.axhline(slip_target, color="k", ls="--", lw=0.8,
                       label="target")
    axes[-1].set_xlabel("training steps")
    for ax in axes:
        ax.grid(alpha=0.3)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="best", fontsize=8)
    fig.suptitle(title)
    _save(fig, path)


def plot_sac_internals(progress_csv, path, title=""):
    """SAC losses and entropy coefficient (SB3 progress.csv)."""
    d = _read_csv(progress_csv)
    steps = d["timetotal_timesteps"]
    panels = [("traincritic_loss", "critic loss"),
              ("trainactor_loss", "actor loss"),
              ("trainent_coef", "entropy coefficient α")]
    fig, axes = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
    for ax, (key, label) in zip(axes, panels):
        if key in d:
            ok = ~np.isnan(d[key])
            ax.plot(steps[ok], d[key][ok], color="tab:blue")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    axes[2].set_yscale("log")
    axes[-1].set_xlabel("training steps")
    fig.suptitle(title)
    _save(fig, path)


def plot_eval(track, episodes, path, title="", slip_target=None,
              finish_s=None):
    """Trained agent: trajectory, slip angle, steering, speed/throttle."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    ax_t, ax_b, ax_d, ax_v = axes.ravel()
    draw_track(ax_t, track, finish_s)
    for i, ep in enumerate(episodes):
        color = "tab:red" if ep["off_track"] else f"C{i % 10}"
        t = np.linspace(0, ep["time"], len(ep["slip_deg"]))
        ax_t.plot(ep["x"], ep["y"], color=color, lw=0.8)
        ax_b.plot(t, ep["slip_deg"], color=color, lw=0.8)
        ax_d.plot(t, ep["steer_deg"], color=color, lw=0.8)
        ax_v.plot(t, ep["speed"], color=color, lw=0.8)
        ax_v.plot(t, ep["accel_cmd"] * 5, color=color, lw=0.5, ls=":")
    if slip_target is not None:
        ax_b.axhline(slip_target, color="k", ls="--", lw=0.8,
                     label="target")
        ax_b.legend()
    ax_t.set_title("trajectories (red = off track or stopped)")
    ax_b.set_title("slip angle β [°]")
    ax_d.set_title("steering angle δ [°] (> 0 = left)")
    ax_d.axhline(0, color="k", lw=0.5)
    ax_v.set_title("speed [m/s] (solid), throttle × 5 (dotted)")
    for ax in (ax_b, ax_d, ax_v):
        ax.set_xlabel("time [s]")
        ax.grid(alpha=0.3)
    fig.suptitle(title)
    _save(fig, path)


def _save(fig, path):
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_checkpoints(steps, hold, path, title="", full=20.0, ok=None):
    """Drift hold time of each saved checkpoint (mean and min over the
    evaluation episodes)."""
    hold = np.asarray(hold)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(steps, hold.mean(axis=1), "o-", color="tab:red",
            label="mean over episodes")
    ax.plot(steps, hold.min(axis=1), "v--", color="tab:red", alpha=0.5,
            label="worst episode")
    ax.axhline(full, color="k", ls="--", lw=0.8, label="full episode")
    if ok is not None:
        ax.axhline(ok, color="tab:green", ls=":", label="counts as held")
    ax.set_xlabel("training steps (checkpoint)")
    ax.set_ylabel("drift held [s]")
    ax.set_ylim(0, full * 1.05)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title(title)
    _save(fig, path)


def plot_vs_reference(track, finish_s, reference, episodes, path, title=""):
    """Runs over arc length next to a reference manoeuvre (black dashed):
    trajectory, speed, slip angle and steering angle."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    ax_t, ax_v, ax_b, ax_d = axes.ravel()
    draw_track(ax_t, track, finish_s)
    s_ref = reference.s
    ax_v.plot(s_ref, reference.v * 3.6, "k--", lw=1, label="paper")
    ax_b.plot(s_ref, np.degrees(reference.beta), "k--", lw=1, label="paper")
    ax_d.plot(s_ref, np.degrees(reference.delta), "k--", lw=1, label="paper")
    for i, ep in enumerate(episodes):
        color = "tab:red" if ep["off_track"] else f"C{i % 10}"
        ax_t.plot(ep["x"], ep["y"], color=color, lw=0.8)
        ax_v.plot(ep["s"], ep["speed"] * 3.6, color=color, lw=0.8)
        ax_b.plot(ep["s"], ep["slip_deg"], color=color, lw=0.8)
        ax_d.plot(ep["s"], ep["steer_deg"], color=color, lw=0.8)
    ax_t.set_title("trajectories (red = off track or time up)")
    ax_v.set_title("speed [km/h]")
    ax_b.set_title("slip angle β [°]")
    ax_d.set_title("steering angle δ [°] (> 0 = left)")
    for ax in (ax_v, ax_b, ax_d):
        ax.set_xlabel("arc length s [m]")
        ax.set_xlim(0, finish_s)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle(title)
    _save(fig, path)
