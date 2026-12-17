"""Exp 03: can SAC hold a ~25° drift on the gravel circle? (plan step 2)

Run from the repo root:
    python -m experiments.exp03_drift_feasibility.train
    python -m experiments.exp03_drift_feasibility.train --steps 300000
Then evaluate:
    python -m experiments.exp03_drift_feasibility.evaluate
"""

import argparse

from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor

from experiments.exp03_drift_feasibility.config import (
    LOGS, MODELS, make_drift_env)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")  # "cuda" on the server
    args = parser.parse_args()

    run_logs = LOGS / f"seed{args.seed}"
    run_logs.mkdir(parents=True, exist_ok=True)
    # Monitor logs return, length, mean slip and speed per episode to
    # logs/seedN/train.monitor.csv (a fixed name: given a bare folder,
    # Monitor would switch to folder/monitor.csv once the folder exists)
    env = Monitor(make_drift_env(), str(run_logs / "train"),
                  info_keywords=("ep_mean_slip_deg", "ep_mean_speed"))

    # hyperparameters from docs/CONTEXT.md (Fuchs et al., Haarnoja et al.)
    model = SAC(
        "MlpPolicy", env,
        learning_rate=3e-4,
        gamma=0.98,
        buffer_size=1_000_000,
        batch_size=256,
        learning_starts=5_000,
        ent_coef="auto",
        target_entropy=-2.0,
        policy_kwargs=dict(net_arch=[256, 256]),
        seed=args.seed,
        device=args.device,
        verbose=1,
    )
    # losses and entropy coefficient -> logs/seedN/progress.csv
    model.set_logger(configure(str(run_logs),
                               ["stdout", "csv"]))
    checkpoints = CheckpointCallback(
        save_freq=25_000, save_path=str(MODELS),
        name_prefix=f"sac_seed{args.seed}")
    try:
        model.learn(total_timesteps=args.steps, callback=checkpoints,
                    log_interval=20)
    except KeyboardInterrupt:
        # Ctrl+C stops training early; the model so far is still saved
        print(f"stopped at {model.num_timesteps} steps")
    model.save(MODELS / f"sac_seed{args.seed}_final")
    print(f"saved {MODELS / f'sac_seed{args.seed}_final.zip'}")


if __name__ == "__main__":
    main()
