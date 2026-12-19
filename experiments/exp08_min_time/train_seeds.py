"""Run exp08 starts and seeds in parallel, one process and one torch
thread each; logs go to results/exp08_min_time/<start>/train_seedN.log.

Run from the repo root:
    python -m experiments.exp08_min_time.train_seeds                  # warm + scratch, seed 0
    python -m experiments.exp08_min_time.train_seeds --seeds 0 1 2 --starts warm
    python -m experiments.exp08_min_time.train_seeds --reward floor   # run 2
"""

import argparse
import subprocess
import sys

from experiments.exp08_min_time.config import REWARDS, STARTS, paths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--starts", nargs="+", choices=STARTS,
                        default=list(STARTS))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--steps", type=int, default=300_000)
    parser.add_argument("--reward", choices=REWARDS, default="progress")
    args = parser.parse_args()
    procs = []
    for start in args.starts:
        out = paths(start, args.reward)["models"].parent
        out.mkdir(parents=True, exist_ok=True)
        for seed in args.seeds:
            log = open(out / f"train_seed{seed}.log", "w")
            cmd = [sys.executable, "-m", "experiments.exp08_min_time.train",
                   "--start", start, "--seed", str(seed),
                   "--steps", str(args.steps), "--threads", "1",
                   "--reward", args.reward]
            procs.append((start, seed, subprocess.Popen(
                cmd, stdout=log, stderr=subprocess.STDOUT)))
            print(f"{start} seed {seed} started (log: {log.name})")
    for start, seed, p in procs:
        print(f"{start} seed {seed} finished with exit code {p.wait()}")


if __name__ == "__main__":
    main()
