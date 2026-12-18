"""Exp 05: once in a drift, can SAC learn to hold it?

Same as exp03, but every episode starts already drifting (like the
exp04 physics check, which showed a held drift is possible) and the
crash penalty is -10 instead of -50.

Run from the repo root:
    python -m experiments.exp05_drift_hold.train
    python -m experiments.exp05_drift_hold.train --steps 300000
Then evaluate:
    python -m experiments.exp05_drift_hold.evaluate
"""

import argparse

from experiments.exp05_drift_hold.config import (
    LOGS, MODELS, make_drift_env)
from src.training import train_sac


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")  # "cuda" on the server
    args = parser.parse_args()
    train_sac(make_drift_env(), LOGS, MODELS, args.steps, args.seed,
              args.device)


if __name__ == "__main__":
    main()
