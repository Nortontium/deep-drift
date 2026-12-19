"""Exp 07 evaluation.

training_seedN.png       return, time on track, speed over training
sac_internals_seedN.png  critic/actor loss, entropy coefficient
eval_seedN.png           every checkpoint's run next to the paper
gifs/run_seedN.gif       the final model driving, with the target line,
                         a ghost of the target car and live curves

Prints Cai et al.'s metrics (Table I) per checkpoint. The start is always
the same and the policy deterministic, so one run per checkpoint.

Run from the repo root after training:
    python -m experiments.exp07_cai_reference.evaluate
    python -m experiments.exp07_cai_reference.evaluate --seeds 0 1 2
    python -m experiments.exp07_cai_reference.evaluate --reference paper
    python -m experiments.exp07_cai_reference.evaluate --reference paper --physics tavernini
"""

import argparse
import re

import numpy as np

from experiments.exp07_cai_reference.config import (
    PHYSICS, REFERENCES, SPEED_REWARDS, get_reference, make_cai_env, paths)
from src.agents.sac_agent import SACAgent
from src.animate import animate_run, record_run
from src.plotting import plot_sac_internals, plot_training, plot_vs_reference

PAPER = "9.215 s, peak |β| ≈ 54°, min ≈ 14 km/h, exit 44 km/h"


def metrics(rec, steps, info):
    """Cai et al. Table I metrics for one run."""
    cte = np.mean([abs(st["e_y"]) for st in steps])
    hae = np.degrees(np.mean([abs(st["e_psi"]) for st in steps]))
    steer = np.array([st["steer"] for st in steps])
    smos = (np.mean([np.std(steer[i:i + 10])
                     for i in range(len(steer) - 9)])
            if len(steer) >= 10 else np.nan)
    beta = np.abs(np.degrees((rec[:, 4] + np.pi) % (2 * np.pi) - np.pi))
    end = (f"{info['time']:.2f} s" if info.get("finished")
           else f"time up at s = {rec[-1, 5]:.0f} m" if info.get("truncated")
           else f"spun at s = {rec[-1, 5]:.0f} m" if info.get("spun")
           else "sideways at finish" if info.get("bad_finish")
           else f"off at s = {rec[-1, 5]:.0f} m")
    return (f"{end:>15}  C.T.E. {cte:4.2f} m  H.A.E. {hae:5.1f}°  "
            f"max {rec[:, 3].max() * 3.6:3.0f} km/h  "
            f"avg {rec[:, 3].mean() * 3.6:3.0f} km/h  "
            f"min {rec[:, 3].min() * 3.6:3.0f} km/h  SMOS {smos:.3f}  "
            f"max slip {beta.max():3.0f}°")


def to_episode(rec, info):
    """Recorded run in the format plot_vs_reference expects (100 Hz)."""
    return {"x": rec[:, 0], "y": rec[:, 1], "s": rec[:, 5],
            "speed": rec[:, 3],
            "slip_deg": np.degrees((rec[:, 4] + np.pi) % (2 * np.pi) - np.pi),
            "steer_deg": np.full(len(rec), np.nan),
            "off_track": not (info.get("finished") or info.get("truncated"))}


def evaluate_seed(s, reference, speed="capped", physics="gymkhana"):
    p = paths(reference, speed, physics)
    LOGS, MODELS, FIGURES = p["logs"], p["models"], p["figures"]
    plot_training(LOGS / f"seed{s}" / "train.monitor.csv",
                  FIGURES / f"training_seed{s}.png",
                  title=f"SAC training, Cai et al., {reference} reference "
                        f"(seed {s})")
    plot_sac_internals(LOGS / f"seed{s}" / "progress.csv",
                       FIGURES / f"sac_internals_seed{s}.png",
                       title=f"SAC internals (seed {s})")

    env = make_cai_env(reference, speed, physics)
    gk = env.unwrapped
    finish_s = env.get_wrapper_attr("finish_s")
    ckpts = sorted(MODELS.glob(f"sac_seed{s}_*_steps.zip"),
                   key=lambda p: int(re.search(r"_(\d+)_steps", p.name)[1]))
    if (MODELS / f"sac_seed{s}_final.zip").exists():   # missing if stopped
        ckpts.append(MODELS / f"sac_seed{s}_final.zip")
    episodes = []
    for path in ckpts:
        rec, steps, info = record_run(env, SACAgent(path))
        episodes.append(to_episode(rec, info))
        print(f"{path.stem:>24}: {metrics(rec, steps, info)}")

    plot_vs_reference(gk.track, finish_s, get_reference(reference),
                      episodes, FIGURES / f"eval_seed{s}.png",
                      title=f"SAC checkpoints vs. {reference} reference "
                            f"(seed {s}; red = off track, last = final model)")
    animate_run(gk.track, finish_s, env.tr, rec, p["gifs"] / f"run_seed{s}.gif",
                title=f"exp07 final model ({reference}, seed {s}): "
                      + ("finished in %.2f s" % info["time"]
                         if info.get("finished") else
                         "time up after %.2f s" % info["time"]
                         if info.get("truncated") else
                         "spun after %.2f s" % info["time"]
                         if info.get("spun") else
                         "sideways at the finish after %.2f s" % info["time"]
                         if info.get("bad_finish") else
                         "off track after %.2f s" % info["time"]))
    return metrics(rec, steps, info)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--reference", choices=REFERENCES, default="easy")
    parser.add_argument("--speed-reward", choices=SPEED_REWARDS,
                        default="capped",
                        help="capped (default) or cai: Cai's uncapped factor v")
    parser.add_argument("--physics", choices=PHYSICS, default="gymkhana",
                        help="tavernini: the paper's own car model")
    args = parser.parse_args()
    finals = {}
    for s in args.seeds:
        print(f"--- seed {s}")
        finals[s] = evaluate_seed(s, args.reference, args.speed_reward,
                                  args.physics)
    print("--- final models")
    for s, m in finals.items():
        print(f"seed {s}: {m}")
    if args.reference == "paper":
        print(f"{'paper':>7}: {PAPER}")
    else:
        print(f"{'easy':>7}: 11.3 s along its line, peak |β| 30°, "
              "min ≈ 11 km/h")


if __name__ == "__main__":
    main()
