"""Exp 03 evaluation: three figures per seed.

training_seedN.png       return, time on track, mean slip over training
sac_internals_seedN.png  critic/actor loss, entropy coefficient
eval_seedN.png           trained agent: path, slip, steering, speed

Run from the repo root after training:
    python -m experiments.exp03_drift_feasibility.evaluate
    python -m experiments.exp03_drift_feasibility.evaluate --seed 1
"""

import argparse

import numpy as np

from experiments.exp03_drift_feasibility.config import (
    FIGURES, LOGS, MODELS, TARGET_SLIP_DEG, make_drift_env)
from src.agents.sac_agent import SACAgent
from src.plotting import plot_eval, plot_sac_internals, plot_training
from src.rollout import run_episode

N_EPISODES = 5


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", help="default: final model of --seed")
    args = parser.parse_args()
    model = args.model or MODELS / f"sac_seed{args.seed}_final.zip"

    s = args.seed
    plot_training(LOGS / f"seed{s}" / "train.monitor.csv",
                  FIGURES / f"training_seed{s}.png",
                  title=f"SAC training, slip reward, gravel circle (seed {s})",
                  slip_target=TARGET_SLIP_DEG)
    plot_sac_internals(LOGS / f"seed{s}" / "progress.csv",
                       FIGURES / f"sac_internals_seed{s}.png",
                       title=f"SAC internals (seed {s})")

    env = make_drift_env()
    agent = SACAgent(model)
    episodes = [run_episode(env, agent) for _ in range(N_EPISODES)]

    # a stable drift: slip stays near the target in the second half
    for i, ep in enumerate(episodes):
        slip = ep["slip_deg"]
        # recorded β adds up over spins; wrap to ±180° like the reward
        half = (slip[len(slip) // 2:] + 180) % 360 - 180
        spins = int(np.ptp(slip) // 360)
        status = "off track or stopped" if ep["off_track"] else "held"
        print(f"episode {i}: {status} after {ep['time']:.1f} s, "
              f"slip 2nd half {half.mean():.1f}° ± {half.std():.1f}°, "
              f"{spins} full spins")

    plot_eval(env.unwrapped.track, episodes, FIGURES / f"eval_seed{s}.png",
              title=f"Trained agent, target β = {TARGET_SLIP_DEG}° "
                    f"(seed {s})",
              slip_target=TARGET_SLIP_DEG)


if __name__ == "__main__":
    main()
