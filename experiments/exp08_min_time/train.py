"""Exp 08: follow Tavernini's optimal line as fast as possible (reward
pays for progress, not for matching the reference speed), on
Tavernini's own car model. See config.py for what differs from exp07.

Run from the repo root (300k steps ≈ 50 min each):
    python -m experiments.exp08_min_time.train --start warm
    python -m experiments.exp08_min_time.train --start scratch
Both starts with several seeds in parallel:
    python -m experiments.exp08_min_time.train_seeds
Then:
    python -m experiments.exp08_min_time.evaluate --start warm
"""

import argparse

import torch

from experiments.exp08_min_time.config import (
    BATCH_SIZE, GAMMA, NET_ARCH, STARTS, WARM_MODEL, make_exp08_env, paths)
from src.envs.cai import REWARD_KEYS
from src.training import train_sac


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", choices=STARTS, default="warm")
    parser.add_argument("--steps", type=int, default=300_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=0,
                        help="torch threads (1 when running in parallel)")
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    if args.start == "warm" and not WARM_MODEL.exists():
        raise SystemExit(f"warm start needs {WARM_MODEL} (exp07, not in git)")
    p = paths(args.start)
    train_sac(make_exp08_env(), p["logs"], p["models"], args.steps,
              args.seed, args.device, episode_keys=REWARD_KEYS,
              batch_size=BATCH_SIZE, net_arch=NET_ARCH, gamma=GAMMA,
              init_model=WARM_MODEL if args.start == "warm" else None)


if __name__ == "__main__":
    main()
