"""Exp 07: can SAC learn Tavernini's fastest gravel manoeuvre with Cai
et al.'s trajectory-following method (adapted, see src/envs/cai.py)?

Run from the repo root:
    python -m experiments.exp07_cai_reference.train            # 300k ≈ 35 min
    python -m experiments.exp07_cai_reference.train --steps 100000
Then evaluate:
    python -m experiments.exp07_cai_reference.evaluate
"""

import argparse

from experiments.exp07_cai_reference.config import (
    BATCH_SIZE, LOGS, MODELS, NET_ARCH, make_cai_env)
from src.envs.cai import REWARD_KEYS
from src.training import train_sac


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=300_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")  # "cuda" on the server
    args = parser.parse_args()
    train_sac(make_cai_env(), LOGS, MODELS, args.steps, args.seed,
              args.device, episode_keys=REWARD_KEYS,
              batch_size=BATCH_SIZE, net_arch=NET_ARCH)


if __name__ == "__main__":
    main()
