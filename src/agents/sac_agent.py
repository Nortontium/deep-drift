"""Trained SAC policy with the same act(obs) interface as the baselines."""

from stable_baselines3 import SAC


class SACAgent:
    def __init__(self, model_path, device="cpu"):
        self.model = SAC.load(model_path, device=device)

    def act(self, obs):
        action, _ = self.model.predict(obs, deterministic=True)
        return action
