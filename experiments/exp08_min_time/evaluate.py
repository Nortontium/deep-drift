"""Exp 08 evaluation: figures, every checkpoint's run with Cai's
metrics, and a GIF of the final model (as exp07).

Run from the repo root after training:
    python -m experiments.exp08_min_time.evaluate --start warm
    python -m experiments.exp08_min_time.evaluate --start scratch --seeds 0 1 2
    python -m experiments.exp08_min_time.evaluate --reward floor --start warm
"""

import argparse
import re

from experiments.exp07_cai_reference.evaluate import metrics, to_episode
from experiments.exp08_min_time.config import (
    REWARDS, STARTS, get_reference, make_exp08_env, paths)
from src.agents.sac_agent import SACAgent
from src.animate import animate_run, record_run
from src.plotting import plot_sac_internals, plot_training, plot_vs_reference

PAPER = "9.215 s, peak |β| ≈ 54°, min ≈ 14 km/h, exit 44 km/h"


def outcome(info):
    t = info["time"]
    return (f"finished in {t:.2f} s" if info.get("finished") else
            f"time up after {t:.2f} s" if info.get("truncated") else
            f"spun after {t:.2f} s" if info.get("spun") else
            f"sideways at the finish after {t:.2f} s"
            if info.get("bad_finish") else f"off track after {t:.2f} s")


def evaluate_seed(s, start, reward="progress"):
    p = paths(start, reward)
    start = start if reward == "progress" else f"floor_{start}"
    plot_training(p["logs"] / f"seed{s}" / "train.monitor.csv",
                  p["figures"] / f"training_seed{s}.png",
                  title=f"exp08 SAC training, {start} start (seed {s})")
    plot_sac_internals(p["logs"] / f"seed{s}" / "progress.csv",
                       p["figures"] / f"sac_internals_seed{s}.png",
                       title=f"SAC internals (seed {s})")
    env = make_exp08_env(reward)
    gk = env.unwrapped
    finish_s = env.get_wrapper_attr("finish_s")
    ckpts = sorted(p["models"].glob(f"sac_seed{s}_*_steps.zip"),
                   key=lambda q: int(re.search(r"_(\d+)_steps", q.name)[1]))
    if (p["models"] / f"sac_seed{s}_final.zip").exists():
        ckpts.append(p["models"] / f"sac_seed{s}_final.zip")
    episodes = []
    for path in ckpts:
        rec, steps, info = record_run(env, SACAgent(path))
        episodes.append(to_episode(rec, info))
        print(f"{path.stem:>24}: {metrics(rec, steps, info)}")
    plot_vs_reference(gk.track, finish_s, get_reference(), episodes,
                      p["figures"] / f"eval_seed{s}.png",
                      title=f"exp08 checkpoints vs. Tavernini Fig. 9 "
                            f"({start}, seed {s}; last = final model)")
    animate_run(gk.track, finish_s, env.tr, rec,
                p["gifs"] / f"run_seed{s}.gif",
                title=f"exp08 final model ({start}, seed {s}): "
                      + outcome(info))
    return metrics(rec, steps, info)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", choices=STARTS, default="warm")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--reward", choices=REWARDS, default="progress")
    args = parser.parse_args()
    finals = {s: evaluate_seed(s, args.start, args.reward) for s in args.seeds}
    print("--- final models")
    for s, m in finals.items():
        print(f"seed {s}: {m}")
    print(f"{'paper':>7}: {PAPER}")


if __name__ == "__main__":
    main()
