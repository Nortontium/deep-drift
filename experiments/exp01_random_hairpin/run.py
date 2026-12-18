"""Exp 01: random agent on the gravel hairpin (baseline).

Run from the repo root:
    python -m experiments.exp01_random_hairpin.run
"""

from pathlib import Path

import numpy as np

from src.agents.random_agent import RandomAgent
from src.envs.hairpin import make_env
from src.plotting import plot_episodes
from src.rollout import run_episode

N_EPISODES = 50
SEED = 0
OUT = Path("results/exp01_random_hairpin/figures")


def main():
    env = make_env(surface="gravel", drive="rwd")
    agent = RandomAgent(env.action_space, seed=SEED)
    episodes = [run_episode(env, agent) for _ in range(N_EPISODES)]

    n_fin = sum(ep["finished"] for ep in episodes)
    max_slip = max(np.abs(ep["slip_deg"]).max() for ep in episodes)
    mean_ret = np.mean([ep["return"] for ep in episodes])
    print(f"finished {n_fin}/{N_EPISODES}, mean return {mean_ret:.1f}, "
          f"max |slip| {max_slip:.1f}°")

    gk = env.unwrapped
    plot_episodes(gk.track, env.finish_s, episodes,
                  OUT / "trajectories.png",
                  title=f"Random agent, gravel RWD, {N_EPISODES} episodes")


if __name__ == "__main__":
    main()
