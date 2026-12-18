"""Exp 03: can SAC hold a ~25° drift on the gravel circle? (plan step 2)

Run from the repo root:
    python -m experiments.exp03_drift_feasibility.train
    python -m experiments.exp03_drift_feasibility.train --steps 300000
Then evaluate:
    python -m experiments.exp03_drift_feasibility.evaluate
"""

import argparse

from experiments.exp03_drift_feasibility.config import (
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
