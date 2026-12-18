"""Exp 06: can a hand-written driver fly Tavernini's fastest gravel
manoeuvre (RWD, Fig. 9) in our env?

The driver follows the paper's speed, slip angle and steering over arc
length with feedback (src/agents/reference_driver.py). Sweeps the
feedback gains, at the agent's limits (10 Hz, 1 rad/s steering).
Success shows the manoeuvre exists in the simulator; failure only shows
that this driver can't do it.

Run from the repo root:
    python -m experiments.exp06_reference_driver.run
"""

import itertools
from pathlib import Path

import numpy as np

from src.agents.reference_driver import ReferenceDriver
from src.envs.hairpin import make_env
from src.plotting import plot_vs_reference
from src.reference import load_reference
from src.rollout import run_episode

K_BETA = [0.5, 1.0, 2.0, 4.0]
K_N = [0.0, 0.05, 0.1]
K_C = [0.0, 0.5, 1.0]
K_V = [0.5, 1.0, 2.0]
OUT = Path("results/exp06_reference_driver/figures")


def summary(ep):
    beta = np.abs(ep["slip_deg"])
    i = int(np.argmax(beta))
    end = f"{ep['time']:.2f} s" if ep["finished"] else \
        f"off at s = {ep['s'][-1]:.0f} m"
    return (f"{end:>16}, peak |β| {beta[i]:4.0f}° at s = {ep['s'][i]:4.0f} m, "
            f"min {ep['speed'].min() * 3.6:4.0f} km/h, "
            f"exit {ep['speed'][-1] * 3.6:4.0f} km/h")


def main():
    env = make_env(surface="gravel", drive="rwd")
    ref = load_reference()
    runs = []
    for gains in itertools.product(K_BETA, K_N, K_C, K_V):
        kb, kn, kc, kv = gains
        ep = run_episode(env, ReferenceDriver(env, ref, k_beta=kb, k_n=kn,
                                              k_c=kc, k_v=kv))
        runs.append((gains, ep))
    # finished runs first (fastest first), then by how far they got
    runs.sort(key=lambda r: (not r[1]["finished"],
                             r[1]["time"] if r[1]["finished"]
                             else -r[1]["s"][-1]))
    n_fin = sum(ep["finished"] for _, ep in runs)
    print(f"{n_fin}/{len(runs)} settings finished. Best 5:")
    for (kb, kn, kc, kv), ep in runs[:5]:
        print(f"  k_beta {kb}, k_n {kn}, k_c {kc}, k_v {kv}: {summary(ep)}")
    print("  paper (Tavernini Fig. 9, Table 4):        9.215 s, "
          "peak |β| ≈ 53° at s ≈ 40 m, min ≈ 17 km/h, exit 44 km/h")

    (kb, kn, kc, kv), best = runs[0]
    plot_vs_reference(env.unwrapped.track, env.finish_s, ref, [best],
                      OUT / "best_run.png",
                      title=f"Reference driver, best of {len(runs)} "
                            f"(k_beta {kb}, k_n {kn}, k_c {kc}, k_v {kv})")


if __name__ == "__main__":
    main()
