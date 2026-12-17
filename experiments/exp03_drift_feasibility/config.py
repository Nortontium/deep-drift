"""Shared settings for exp03 training and evaluation."""

from pathlib import Path

from src.envs.circle import make_env
from src.envs.rewards import SlipReward

TARGET_SLIP_DEG = -25.0   # left circle: rear out = negative β
OUT = Path("results/exp03_drift_feasibility")
MODELS = OUT / "models"
LOGS = OUT / "logs"
FIGURES = OUT / "figures"


def make_drift_env():
    """Gravel circle R=10 m, RWD, reward for holding the target slip."""
    return SlipReward(make_env(surface="gravel", drive="rwd"),
                      target_deg=TARGET_SLIP_DEG)
