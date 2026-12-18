"""Shared settings for exp07 training and evaluation."""

from pathlib import Path

from src.envs.cai import CaiDrift
from src.envs.hairpin import make_env
from src.reference import load_reference
from src.reference.trajectory import Trajectory

OUT = Path("results/exp07_cai_reference")
MODELS = OUT / "models"
LOGS = OUT / "logs"
FIGURES = OUT / "figures"

# Cai et al. 2020, Fig. 6 and Sec. IV-A
NET_ARCH = dict(pi=[512, 256], qf=[256, 256])
BATCH_SIZE = 512


def make_cai_env():
    """Paper's hairpin (gravel, RWD, 55 km/h start); Cai's state, reward
    and action smoothing around Tavernini's reference trajectory."""
    env = make_env(surface="gravel", drive="rwd")
    return CaiDrift(env, Trajectory(load_reference(),
                                    env.unwrapped.track.centerline))
