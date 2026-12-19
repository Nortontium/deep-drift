"""Exp 09: the plan's main agent, progress reward only (see config.py).

Run from the repo root (300k steps ≈ 50 min):
    python -m experiments.exp09_speed_only.train
Then:
    python -m experiments.exp09_speed_only.evaluate
"""

import argparse

from experiments.exp09_speed_only.config import make_exp09_env, paths
from src.envs.cai import REWARD_KEYS
from src.training import train_sac


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=300_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    p = paths()
    # the plan's starting hyperparameters: train_sac's defaults
    train_sac(make_exp09_env(), p["logs"], p["models"], args.steps,
              args.seed, args.device, episode_keys=REWARD_KEYS)


if __name__ == "__main__":
    main()
