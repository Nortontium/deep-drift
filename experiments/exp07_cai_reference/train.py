"""Exp 07: can SAC learn Tavernini's fastest gravel manoeuvre with Cai
et al.'s trajectory-following method (adapted, see src/envs/cai.py)?

Run from the repo root:
    python -m experiments.exp07_cai_reference.train            # easy, 300k ≈ 35 min
    python -m experiments.exp07_cai_reference.train --reference paper
Then evaluate (same --reference):
    python -m experiments.exp07_cai_reference.evaluate
"""

import argparse

from experiments.exp07_cai_reference.config import (
    BATCH_SIZE, NET_ARCH, REFERENCES, make_cai_env, paths)
from src.envs.cai import REWARD_KEYS
from src.training import train_sac


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=300_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")  # "cuda" on the server
    parser.add_argument("--reference", choices=REFERENCES, default="easy")
    args = parser.parse_args()
    p = paths(args.reference)
    train_sac(make_cai_env(args.reference), p["logs"], p["models"],
              args.steps, args.seed,
              args.device, episode_keys=REWARD_KEYS,
              batch_size=BATCH_SIZE, net_arch=NET_ARCH)


if __name__ == "__main__":
    main()
