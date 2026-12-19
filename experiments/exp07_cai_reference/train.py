"""Exp 07: can SAC learn Tavernini's fastest gravel manoeuvre with Cai
et al.'s trajectory-following method (adapted, see src/envs/cai.py)?

Run from the repo root:
    python -m experiments.exp07_cai_reference.train            # easy, 300k ≈ 35 min
    python -m experiments.exp07_cai_reference.train --reference paper
    python -m experiments.exp07_cai_reference.train --reference paper --physics tavernini
Proof experiments ("does it work at all?"), 3 seeds in parallel with
the stop rule (see src/training.py):
    python -m experiments.exp07_cai_reference.train_seeds
Then evaluate (same --reference):
    python -m experiments.exp07_cai_reference.evaluate
"""

import argparse

import torch

from experiments.exp07_cai_reference.config import (
    BATCH_SIZE, NET_ARCH, PHYSICS, REFERENCES, SPEED_REWARDS, make_cai_env, paths)
from src.envs.cai import REWARD_KEYS
from src.training import train_sac


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=300_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")  # "cuda" on the server
    parser.add_argument("--reference", choices=REFERENCES, default="easy")
    parser.add_argument("--speed-reward", choices=SPEED_REWARDS,
                        default="capped",
                        help="capped (default) or cai: Cai's uncapped factor v")
    parser.add_argument("--physics", choices=PHYSICS, default="gymkhana",
                        help="tavernini: the paper's own car model")
    parser.add_argument("--stop-rule", action="store_true",
                        help="stop once all runs finish and time is flat")
    parser.add_argument("--threads", type=int, default=0,
                        help="torch threads (1 when running seeds in parallel)")
    args = parser.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    p = paths(args.reference, args.speed_reward, args.physics)
    train_sac(make_cai_env(args.reference, args.speed_reward, args.physics),
              p["logs"], p["models"],
              args.steps, args.seed,
              args.device, episode_keys=REWARD_KEYS,
              batch_size=BATCH_SIZE, net_arch=NET_ARCH,
              stop_rule=args.stop_rule)


if __name__ == "__main__":
    main()
