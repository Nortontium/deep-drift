"""Exp 07 evaluation.

training_seedN.png       return, time on track, mean speed over training
sac_internals_seedN.png  critic/actor loss, entropy coefficient
eval_seedN.png           every checkpoint's run next to the paper

The start is always the same and the policy is deterministic, so one
episode per checkpoint is enough.

Run from the repo root after training:
    python -m experiments.exp07_sac_reference.evaluate
    python -m experiments.exp07_sac_reference.evaluate --seed 1
"""

import argparse
import re

from experiments.exp06_reference_driver.run import summary
from experiments.exp07_sac_reference.config import (
    FIGURES, LOGS, MODELS, make_reference_env)
from src.agents.sac_agent import SACAgent
from src.plotting import plot_sac_internals, plot_training, plot_vs_reference
from src.rollout import run_episode


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    s = args.seed

    plot_training(LOGS / f"seed{s}" / "train.monitor.csv",
                  FIGURES / f"training_seed{s}.png",
                  title=f"SAC training, Tavernini reference, gravel hairpin "
                        f"(seed {s})")
    plot_sac_internals(LOGS / f"seed{s}" / "progress.csv",
                       FIGURES / f"sac_internals_seed{s}.png",
                       title=f"SAC internals (seed {s})")

    env = make_reference_env()
    ckpts = sorted(MODELS.glob(f"sac_seed{s}_*_steps.zip"),
                   key=lambda p: int(re.search(r"_(\d+)_steps", p.name)[1]))
    ckpts.append(MODELS / f"sac_seed{s}_final.zip")
    episodes = []
    for path in ckpts:
        ep = run_episode(env, SACAgent(path))
        episodes.append(ep)
        print(f"{path.stem:>24}: {summary(ep)}")
    print(f"{'paper':>24}:          9.215 s, peak |β| ≈ 54° at s ≈ 40 m, "
          "min ≈ 14 km/h, exit 44 km/h")

    plot_vs_reference(env.unwrapped.track, env.get_wrapper_attr("finish_s"),
                      env.reference, episodes, FIGURES / f"eval_seed{s}.png",
                      title=f"SAC checkpoints vs. Tavernini (seed {s}; "
                            f"red = off track, last = final model)")


if __name__ == "__main__":
    main()
