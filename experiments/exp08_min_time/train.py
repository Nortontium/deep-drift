"""Exp 08: follow Tavernini's optimal line as fast as possible (reward
pays for progress, not for matching the reference speed), on
Tavernini's own car model. See config.py for what differs from exp07.

Run from the repo root (300k steps ≈ 50 min each):
    python -m experiments.exp08_min_time.train --start warm
    python -m experiments.exp08_min_time.train --start scratch
Run 2 (speed floor + time bonus; warm = from run 1's warm model):
    python -m experiments.exp08_min_time.train --reward floor --start warm
Both starts with several seeds in parallel:
    python -m experiments.exp08_min_time.train_seeds
Then:
    python -m experiments.exp08_min_time.evaluate --start warm
"""

import argparse

import torch

from experiments.exp08_min_time.config import (
    BATCH_SIZE, GAMMA, NET_ARCH, REWARDS, STARTS, make_exp08_env, paths,
    warm_model)
from src.envs.cai import REWARD_KEYS
from src.training import train_sac


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", choices=STARTS, default="warm")
    parser.add_argument("--reward", choices=REWARDS, default="progress")
    parser.add_argument("--steps", type=int, default=300_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=0,
                        help="torch threads (1 when running in parallel)")
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    init = warm_model(args.reward) if args.start == "warm" else None
    if init is not None and not init.exists():
        raise SystemExit(f"warm start needs {init} (local, not in git)")
    p = paths(args.start, args.reward)
    train_sac(make_exp08_env(args.reward), p["logs"], p["models"], args.steps,
              args.seed, args.device, episode_keys=REWARD_KEYS,
              batch_size=BATCH_SIZE, net_arch=NET_ARCH, gamma=GAMMA,
              init_model=init)


if __name__ == "__main__":
    main()
