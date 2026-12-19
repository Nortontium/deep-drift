"""SAC training loop shared by the RL experiments."""

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor

# per-episode values the reward wrappers put into info at episode end
EPISODE_KEYS = ("ep_mean_slip_deg", "ep_mean_speed", "ep_hold_s")


class ConvergenceCheck:
    """Stop rule for proof experiments ("does it work at all?").

    Stop when, in the last ``window`` steps, every episode finished and
    the median finish time is less than ``min_gain`` seconds better than
    in the window before. Needs two full windows of data first.
    """

    def __init__(self, window=50_000, min_gain=0.1):
        self.window, self.min_gain = window, min_gain
        self.steps, self.finished, self.times = [], [], []

    def add_episode(self, step, finished, time):
        self.steps.append(step)
        self.finished.append(bool(finished))
        self.times.append(float(time))

    def should_stop(self):
        if not self.steps or self.steps[-1] < 2 * self.window:
            return False
        steps = np.array(self.steps)
        fin, t = np.array(self.finished), np.array(self.times)
        now = steps > steps[-1] - self.window
        before = (steps > steps[-1] - 2 * self.window) & ~now
        if not now.any() or not before.any() or not fin[now].all():
            return False
        if not fin[before].any():
            return False
        gain = np.median(t[before & fin]) - np.median(t[now])
        return gain < self.min_gain


class StopWhenConverged(BaseCallback):
    """Feeds every finished episode into a ConvergenceCheck and stops
    training when it says so (checked every ``check_every`` steps)."""

    def __init__(self, check, check_every=5_000):
        super().__init__()
        self.check, self.check_every = check, check_every

    def _on_step(self):
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if done:
                self.check.add_episode(self.num_timesteps,
                                       info.get("finished", False),
                                       info.get("time", np.nan))
        if (self.num_timesteps % self.check_every == 0
                and self.check.should_stop()):
            print(f"stop rule: converged at {self.num_timesteps} steps")
            return False
        return True


def train_sac(env, logs, models, steps, seed=0, device="cpu",
              checkpoint_every=25_000, episode_keys=EPISODE_KEYS,
              batch_size=256, net_arch=(256, 256), stop_rule=False,
              gamma=0.98, init_model=None):
    """Train SAC with the hyperparameters from docs/CONTEXT.md.

    logs/seedN/train.monitor.csv  one row per episode (return, length,
                                  episode_keys)
    logs/seedN/progress.csv       losses and entropy coefficient
    models/sac_seedN_*.zip        checkpoints and final model
    Ctrl+C stops early and still saves the final model.
    init_model: path of a saved SAC to start from (warm start): its
    actor, critics and entropy coefficient, a fresh replay buffer, and
    this run's gamma and seed.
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
        gamma=gamma,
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
    if init_model is not None:
        warm = SAC.load(init_model, device=device)
        model.set_parameters(warm.get_parameters(), exact_match=True)
        # the entropy coefficient is a plain tensor, not in the state dicts
        model.log_ent_coef.data.copy_(warm.log_ent_coef.data)
    model.set_logger(configure(str(run_logs), ["stdout", "csv"]))
    checkpoints = CheckpointCallback(
        save_freq=checkpoint_every, save_path=str(models),
        name_prefix=f"sac_seed{seed}")
    try:
        callbacks = [checkpoints]
        if stop_rule:
            callbacks.append(StopWhenConverged(ConvergenceCheck()))
        model.learn(total_timesteps=steps, callback=callbacks,
                    log_interval=20)
    except KeyboardInterrupt:
        print(f"stopped at {model.num_timesteps} steps")
    final = models / f"sac_seed{seed}_final"
    model.save(final)
    print(f"saved {final}.zip")
