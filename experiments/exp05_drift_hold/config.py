"""Shared settings for exp05 training and evaluation."""

from pathlib import Path

from src.envs.circle import make_env
from src.envs.rewards import SlipReward
from src.envs.starts import DriftStart

TARGET_SLIP_DEG = -25.0   # left circle: rear out = negative β
PENALTY = -10.0           # exp03 used -50, which made trying too costly
OUT = Path("results/exp05_drift_hold")
MODELS = OUT / "models"
LOGS = OUT / "logs"
FIGURES = OUT / "figures"


def make_drift_env():
    """Gravel circle R=10 m, RWD; every episode starts already drifting
    (β -30..-20°, 6 ± 1 m/s), reward for holding the target slip."""
    return SlipReward(DriftStart(make_env(surface="gravel", drive="rwd")),
                      target_deg=TARGET_SLIP_DEG, penalty=PENALTY)
