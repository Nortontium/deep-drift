"""Shared settings for exp07 training and evaluation."""

from pathlib import Path

from src.envs.hairpin import make_env
from src.envs.rewards import ReferenceReward
from src.reference import load_reference

OUT = Path("results/exp07_sac_reference")
MODELS = OUT / "models"
LOGS = OUT / "logs"
FIGURES = OUT / "figures"


def make_reference_env():
    """Paper's hairpin (gravel, RWD, 55 km/h straight start); reward for
    progress while close to Tavernini's speed and slip angle (Fig. 9)."""
    return ReferenceReward(make_env(surface="gravel", drive="rwd"),
                           load_reference())
