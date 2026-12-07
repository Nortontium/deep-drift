"""Exp 02: hand-written agent on the gravel hairpin (baseline).

Sweeps how hard the agent dares to corner (a_lat). The agent is
deterministic, so one episode per setting is enough.

Run from the repo root:
    python -m experiments.exp02_simple_hairpin.run
"""

from pathlib import Path

import numpy as np

from src.agents.simple_agent import SimpleAgent
from src.envs.hairpin import make_env
from src.plotting import plot_episodes
from src.rollout import run_episode

A_LATS = [1.0, 1.5, 2.0, 2.5, 3.0]
OUT = Path("results/exp02_simple_hairpin/figures")


def main():
    env = make_env(surface="gravel", drive="rwd")
    bounds = env.unwrapped.observation_type.bounds
    episodes = []
    for a_lat in A_LATS:
        ep = run_episode(env, SimpleAgent(bounds, a_lat=a_lat))
        episodes.append(ep)
        result = f"{ep['time']:.2f} s" if ep["finished"] else "off track"
        print(f"a_lat {a_lat}: {result}, "
              f"max |slip| {np.abs(ep['slip_deg']).max():.1f}°")

    gk = env.unwrapped
    plot_episodes(gk.track, env.finish_s, episodes,
                  OUT / "trajectories.png",
                  title=f"Simple agent, gravel RWD, a_lat = {A_LATS}")


if __name__ == "__main__":
    main()
