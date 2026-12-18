"""Exp 07: can SAC learn Tavernini's fastest gravel manoeuvre when it is
rewarded for following the paper's speed and slip angle?

Run from the repo root:
    python -m experiments.exp07_sac_reference.train
    python -m experiments.exp07_sac_reference.train --steps 300000
Then evaluate:
    python -m experiments.exp07_sac_reference.evaluate
"""

import argparse

from experiments.exp07_sac_reference.config import (
    LOGS, MODELS, make_reference_env)
from src.envs.rewards import REFERENCE_KEYS
from src.training import train_sac


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")  # "cuda" on the server
    args = parser.parse_args()
    train_sac(make_reference_env(), LOGS, MODELS, args.steps, args.seed,
              args.device, episode_keys=REFERENCE_KEYS)


if __name__ == "__main__":
    main()
