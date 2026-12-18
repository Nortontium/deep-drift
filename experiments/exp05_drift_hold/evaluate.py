"""Exp 05 evaluation: four figures per seed.

training_seedN.png       return, time on track, slip, drift held, speed
sac_internals_seedN.png  critic/actor loss, entropy coefficient
checkpoints_seedN.png    drift hold time of every checkpoint: from when
                         on does the model hold the drift?
eval_seedN.png           final model: path, slip, steering, speed

Run from the repo root after training:
    python -m experiments.exp05_drift_hold.evaluate
"""

import argparse
import re

import numpy as np

from experiments.exp05_drift_hold.config import (
    FIGURES, LOGS, MODELS, TARGET_SLIP_DEG, make_drift_env)
from src.agents.sac_agent import SACAgent
from src.plotting import (
    plot_checkpoints, plot_eval, plot_sac_internals, plot_training)
from src.rollout import run_episode

N_EPISODES = 5
EVAL_SEED = 1000      # same random drift starts for every checkpoint
FULL = 20.0           # episode length in s
HOLD_OK = 15.0        # "holds the drift": the start transient may cost a few s


def hold_time(ep, tol=10.0, v_min=3.0, dt=0.1):
    """Same rule as SlipReward: longest unbroken stretch in the band."""
    beta = (ep["slip_deg"][1:] + 180) % 360 - 180   # skip reset sample
    ok = (np.abs(beta - TARGET_SLIP_DEG) < tol) & (ep["speed"][1:] > v_min)
    best = run = 0
    for o in ok:
        run = run + 1 if o else 0
        best = max(best, run)
    return dt * best


def evaluate(model_path):
    env = make_drift_env()
    env.reset(seed=EVAL_SEED)
    agent = SACAgent(model_path)
    return env, [run_episode(env, agent) for _ in range(N_EPISODES)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    s = args.seed

    plot_training(LOGS / f"seed{s}" / "train.monitor.csv",
                  FIGURES / f"training_seed{s}.png",
                  title=f"SAC training, drift start, gravel circle "
                        f"(seed {s})",
                  slip_target=TARGET_SLIP_DEG)
    plot_sac_internals(LOGS / f"seed{s}" / "progress.csv",
                       FIGURES / f"sac_internals_seed{s}.png",
                       title=f"SAC internals (seed {s})")

    # every checkpoint on the same drift starts
    ckpts = sorted(MODELS.glob(f"sac_seed{s}_*_steps.zip"),
                   key=lambda p: int(re.search(r"_(\d+)_steps", p.name)[1]))
    steps, holds = [], []
    for path in ckpts:
        _, eps = evaluate(path)
        steps.append(int(re.search(r"_(\d+)_steps", path.name)[1]))
        holds.append([hold_time(ep) for ep in eps])
        print(f"{steps[-1]:>7} steps: drift held "
              + " ".join(f"{h:4.1f}" for h in holds[-1]) + " s")
    if steps:
        first = next((st for st, h in zip(steps, holds)
                      if min(h) >= HOLD_OK), None)
        print(f"first checkpoint holding the drift >= {HOLD_OK:.0f} s in "
              f"all {N_EPISODES} episodes: "
              + (f"{first} steps" if first else "none"))
        plot_checkpoints(steps, holds, FIGURES / f"checkpoints_seed{s}.png",
                         title=f"From when on is the drift held? (seed {s})",
                         full=FULL, ok=HOLD_OK)

    env, eps = evaluate(MODELS / f"sac_seed{s}_final.zip")
    for i, ep in enumerate(eps):
        status = "off track or stopped" if ep["off_track"] else "full time"
        print(f"final model, episode {i}: {status} after {ep['time']:.1f} s,"
              f" drift held {hold_time(ep):.1f} s")
    plot_eval(env.unwrapped.track, eps, FIGURES / f"eval_seed{s}.png",
              title=f"Final model, drift start, target β = "
                    f"{TARGET_SLIP_DEG}° (seed {s})",
              slip_target=TARGET_SLIP_DEG)


if __name__ == "__main__":
    main()
