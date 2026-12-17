"""Exp 04: can the model hold a steady 25° drift at all? (no RL)

Self-contained physics check; delete this folder and
results/exp04_drift_physics_check/ to remove it.

The car starts already drifting on the gravel circle (β = -25°, yaw
rate v/R). Then:
  A  fixed steering + throttle (open loop), grid over δ, throttle, v0
  B  simple feedback controller at the agent's settings (10 Hz, 1 rad/s)
  C  same controller with faster steering and/or 100 Hz control
A drift counts as held while |β - target| < 10°, v > 3 m/s, on track.

Run from the repo root:
    python -m experiments.exp04_drift_physics_check.run
"""

import itertools
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.envs.circle import make_env
from src.plotting import draw_track

RADIUS = 10.0
TARGET = np.radians(-25.0)
TOL = np.radians(10.0)
OUT = Path("results/exp04_drift_physics_check/figures")


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def setup(steer_rate=1.0, hz=10):
    env = make_env(radius=RADIUS)
    gk = env.unwrapped
    p = dict(gk.params, sv_max=steer_rate, sv_min=-steer_rate)
    gk.configure({"params": p})
    env.action_repeat = 100 // hz
    return env


def start_drifting(env, v0, delta0):
    """At (R, 0), moving north (tangent), nose turned left by |β|."""
    yaw = np.pi / 2 - TARGET              # velocity angle = yaw + β
    state = [RADIUS, 0.0, delta0, v0, yaw, v0 / RADIUS, TARGET]
    env.reset()
    env.env.reset(options={"states": np.array([state])})
    env.t = 0.0


def run(env, controller, seconds):
    """Returns time the drift was held (s) and the recorded run."""
    gk = env.unwrapped
    car = gk.sim.agents[0]
    s_max = gk.params["s_max"]
    dt = env.action_repeat * gk.timestep
    rec = {"t": [], "beta": [], "x": [], "y": [], "v": [], "delta": []}
    held, broken = 0.0, False
    for k in range(int(seconds / dt)):
        s = car.standard_state
        beta = wrap(s["slip"])
        v = np.hypot(s["v_x"], s["v_y"])
        delta, thr = controller(beta, s["yaw_rate"], v)
        _, _, term, trunc, _ = env.step(
            np.array([np.clip(delta / s_max, -1, 1), np.clip(thr, -1, 1)]))
        for key, val in zip(rec, (k * dt, beta, gk.poses_x[0],
                                  gk.poses_y[0], v, s["delta"])):
            rec[key].append(val)
        ok = abs(beta - TARGET) < TOL and v > 3.0 and not term
        if not ok:
            broken = True
        if not broken:
            held += dt
        if term or trunc:
            break
    return held, {k: np.array(v) for k, v in rec.items()}


def open_loop(delta0, thr):
    return lambda beta, r, v: (delta0, thr)


def feedback(delta0, k_beta, k_r, thr0, v_ref=6.0, k_v=0.3):
    """Counter-steer on β error and yaw-rate error, throttle on speed.

    β more negative than target (rear further out) -> steer right.
    """
    def ctrl(beta, r, v):
        delta = (delta0 + k_beta * (beta - TARGET)
                 + k_r * (r - v / RADIUS))
        return delta, thr0 + k_v * (v_ref - v)
    return ctrl


def test_a():
    env = setup()
    deltas = np.radians(np.arange(-30, 31, 5))
    thrs = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
    best = {}
    for v0 in (5.0, 7.0, 9.0):
        grid = np.zeros((len(thrs), len(deltas)))
        for (i, thr), (j, d) in itertools.product(enumerate(thrs),
                                                  enumerate(deltas)):
            start_drifting(env, v0, d)
            grid[i, j], _ = run(env, open_loop(d, thr), 5.0)
        best[v0] = grid
        i, j = np.unravel_index(grid.argmax(), grid.shape)
        print(f"A  v0={v0}: longest hold {grid.max():.1f} s "
              f"(δ={np.degrees(deltas[j]):.0f}°, throttle={thrs[i]})")
    return deltas, thrs, best


def test_feedback(steer_rate, hz, seconds=20.0):
    env = setup(steer_rate, hz)
    results = []
    for d0, kb, kr, t0 in itertools.product(
            np.radians([-15, -5, 5]), [0.5, 1.0, 2.0], [0.0, 0.2, 0.5],
            [0.1, 0.3, 0.5]):
        start_drifting(env, 6.0, d0)
        held, rec = run(env, feedback(d0, kb, kr, t0), seconds)
        results.append((held, (d0, kb, kr, t0), rec))
    results.sort(key=lambda x: -x[0])
    held, (d0, kb, kr, t0), _ = results[0]
    n_full = sum(r[0] >= seconds - 0.2 for r in results)
    print(f"{steer_rate} rad/s, {hz:>3} Hz: longest hold {held:.1f} s "
          f"of {seconds:.0f} s, {n_full}/{len(results)} settings held "
          f"all the way (best: δ0={np.degrees(d0):.0f}°, kβ={kb}, "
          f"kr={kr}, throttle={t0})")
    return results


def plot(a, fb, track):
    deltas, thrs, grids = a
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    ax = axes[0, 0]
    v0 = max(grids, key=lambda k: grids[k].max())
    im = ax.imshow(grids[v0], origin="lower", aspect="auto", vmin=0,
                   vmax=5, extent=[np.degrees(deltas[0]) - 2.5,
                                   np.degrees(deltas[-1]) + 2.5,
                                   -0.5, len(thrs) - 0.5])
    ax.set_yticks(range(len(thrs)), thrs)
    ax.set_xlabel("fixed steering δ [°]")
    ax.set_ylabel("fixed throttle")
    ax.set_title(f"A: drift held [s] with fixed inputs (v0 = {v0} m/s)")
    fig.colorbar(im, ax=ax)

    ax_b, ax_t = axes[0, 1], axes[1, 0]
    draw_track(ax_t, track)
    for label, results in fb.items():
        held, _, rec = results[0]
        line, = ax_b.plot(rec["t"], np.degrees(rec["beta"]), lw=1,
                          label=f"{label}: {held:.1f} s")
        ax_t.plot(rec["x"], rec["y"], color=line.get_color(), lw=1)
    ax_b.axhspan(-35, -15, color="k", alpha=0.08, label="target ± 10°")
    ax_b.set_xlabel("time [s]")
    ax_b.set_ylabel("slip angle β [°]")
    ax_b.set_title("B/C: best feedback run per setting")
    ax_b.legend(fontsize=8)
    ax_t.set_title("B/C: trajectories of the best runs")

    ax = axes[1, 1]
    for label, results in fb.items():
        ax.plot(sorted([r[0] for r in results], reverse=True), label=label)
    ax.set_xlabel("controller settings (sorted)")
    ax.set_ylabel("drift held [s]")
    ax.set_title("B/C: all controller settings")
    ax.legend(fontsize=8)
    for ax in axes.ravel()[1:]:
        ax.grid(alpha=0.3)
    fig.suptitle("Physics check: can a 25° drift be held on gravel (RWD)?")
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "physics_check.png", dpi=120)


def main():
    a = test_a()
    fb = {}
    for steer_rate, hz in ((1.0, 10), (4.0, 10), (1.0, 100), (4.0, 100)):
        fb[f"{steer_rate:.0f} rad/s, {hz} Hz"] = test_feedback(steer_rate,
                                                               hz)
    plot(a, fb, setup().unwrapped.track)


if __name__ == "__main__":
    main()
