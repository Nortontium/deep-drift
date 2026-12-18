"""Proof experiments: train several seeds in parallel with the stop rule.

Each seed runs as its own process with one torch thread; output goes to
results/exp07_cai_reference/<reference>/train_seedN.log. Up to 300k
steps each; the stop rule ends a seed once every episode finishes and
the time stops improving.

Run from the repo root:
    python -m experiments.exp07_cai_reference.train_seeds
    python -m experiments.exp07_cai_reference.train_seeds --seeds 0 1 2 --reference paper
Then evaluate all seeds:
    python -m experiments.exp07_cai_reference.evaluate --seeds 0 1 2
"""

import argparse
import subprocess
import sys

from experiments.exp07_cai_reference.config import OUT, REFERENCES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--steps", type=int, default=300_000)
    parser.add_argument("--reference", choices=REFERENCES, default="easy")
    args = parser.parse_args()
    (OUT / args.reference).mkdir(parents=True, exist_ok=True)
    procs = []
    for seed in args.seeds:
        log = open(OUT / args.reference / f"train_seed{seed}.log", "w")
        cmd = [sys.executable, "-m", "experiments.exp07_cai_reference.train",
               "--seed", str(seed), "--steps", str(args.steps),
               "--reference", args.reference, "--stop-rule", "--threads", "1"]
        procs.append((seed, subprocess.Popen(cmd, stdout=log,
                                             stderr=subprocess.STDOUT)))
        print(f"seed {seed} started (log: {log.name})")
    for seed, p in procs:
        print(f"seed {seed} finished with exit code {p.wait()}")


if __name__ == "__main__":
    main()
