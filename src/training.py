"""SAC training loop shared by the RL experiments."""

from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor

# per-episode values the reward wrappers put into info at episode end
EPISODE_KEYS = ("ep_mean_slip_deg", "ep_mean_speed", "ep_hold_s")


def train_sac(env, logs, models, steps, seed=0, device="cpu",
              checkpoint_every=25_000, episode_keys=EPISODE_KEYS,
              batch_size=256, net_arch=(256, 256)):
    """Train SAC with the hyperparameters from docs/CONTEXT.md.

    logs/seedN/train.monitor.csv  one row per episode (return, length,
                                  episode_keys)
    logs/seedN/progress.csv       losses and entropy coefficient
    models/sac_seedN_*.zip        checkpoints and final model
    Ctrl+C stops early and still saves the final model.
    """
    run_logs = logs / f"seed{seed}"
    run_logs.mkdir(parents=True, exist_ok=True)
    # fixed file name: given a bare folder, Monitor would switch to
    # folder/monitor.csv once the folder exists
    env = Monitor(env, str(run_logs / "train"), info_keywords=episode_keys)

    # Fuchs et al., Haarnoja et al.
    model = SAC(
        "MlpPolicy", env,
        learning_rate=3e-4,
        gamma=0.98,
        buffer_size=1_000_000,
        batch_size=batch_size,
        learning_starts=5_000,
        ent_coef="auto",
        target_entropy=-2.0,
        policy_kwargs=dict(net_arch=net_arch if isinstance(net_arch, dict)
                           else list(net_arch)),
        seed=seed,
        device=device,
        verbose=1,
    )
    model.set_logger(configure(str(run_logs), ["stdout", "csv"]))
    checkpoints = CheckpointCallback(
        save_freq=checkpoint_every, save_path=str(models),
        name_prefix=f"sac_seed{seed}")
    try:
        model.learn(total_timesteps=steps, callback=checkpoints,
                    log_interval=20)
    except KeyboardInterrupt:
        print(f"stopped at {model.num_timesteps} steps")
    final = models / f"sac_seed{seed}_final"
    model.save(final)
    print(f"saved {final}.zip")
