"""Exp 09 evaluation: figures, every checkpoint's run (compared with
Tavernini's Fig. 9 in the plots only) and a GIF of the final model.

Run from the repo root after training:
    python -m experiments.exp09_speed_only.evaluate
"""

import argparse
import re

from experiments.exp07_cai_reference.evaluate import metrics, to_episode
from experiments.exp08_min_time.evaluate import outcome
from experiments.exp09_speed_only.config import (
    get_reference, make_exp09_env, paths)
from src.agents.sac_agent import SACAgent
from src.animate import animate_run, record_run
from src.plotting import plot_sac_internals, plot_training, plot_vs_reference
from src.reference.trajectory import Trajectory


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    s = parser.parse_args().seed
    p = paths()
    plot_training(p["logs"] / f"seed{s}" / "train.monitor.csv",
                  p["figures"] / f"training_seed{s}.png",
                  title=f"exp09 SAC, progress reward only (seed {s})")
    plot_sac_internals(p["logs"] / f"seed{s}" / "progress.csv",
                       p["figures"] / f"sac_internals_seed{s}.png",
                       title=f"SAC internals (seed {s})")
    env = make_exp09_env()
    gk = env.unwrapped
    ckpts = sorted(p["models"].glob(f"sac_seed{s}_*_steps.zip"),
                   key=lambda q: int(re.search(r"_(\d+)_steps", q.name)[1]))
    if (p["models"] / f"sac_seed{s}_final.zip").exists():
        ckpts.append(p["models"] / f"sac_seed{s}_final.zip")
    episodes = []
    for path in ckpts:
        rec, steps, info = record_run(env, SACAgent(path))
        episodes.append(to_episode(rec, info))
        print(f"{path.stem:>24}: {metrics(rec, steps, info)}")
    print("  (C.T.E./H.A.E. here: offset and heading from the centre line)")
    print("  paper: 9.215 s, peak |β| ≈ 54°, min ≈ 14 km/h, exit 44 km/h")
    plot_vs_reference(gk.track, gk.finish_s, get_reference(), episodes,
                      p["figures"] / f"eval_seed{s}.png",
                      title=f"exp09 checkpoints (progress reward only, "
                            f"seed {s}) vs. Tavernini Fig. 9")
    # the paper's line is drawn in the GIF for comparison only
    ghost = Trajectory(get_reference(), gk.track.centerline)
    animate_run(gk.track, gk.finish_s, ghost, rec,
                p["gifs"] / f"run_seed{s}.gif",
                title=f"exp09 final model (progress only, seed {s}): "
                      + outcome(info))


if __name__ == "__main__":
    main()
