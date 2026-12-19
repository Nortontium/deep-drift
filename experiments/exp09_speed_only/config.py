"""Exp 09: a short preview of the plan's main agent (docs/CONTEXT.md,
step 3): SAC rewarded only for progress (-50 off the road), no
reference line, no slip or drift term, on Tavernini's car model
(gravel, RWD, 55 km/h rolling start). Does it drift on its own?

SAC with the plan's starting hyperparameters (src/training.py
defaults: 256x256 networks, batch 256, gamma 0.98), from scratch.
"""

from pathlib import Path

from src.envs.speed_only import SpeedOnly
from src.envs.tavernini.env import make_env
from src.reference import RWD_1M_PATH, load_reference

OUT = Path("results/exp09_speed_only")


def paths():
    return {"models": OUT / "models", "logs": OUT / "logs",
            "figures": OUT / "figures", "gifs": OUT / "gifs"}


def get_reference():
    """Tavernini's Fig. 9, only for comparing in plots (not used in
    training)."""
    return load_reference(RWD_1M_PATH)


def make_exp09_env():
    return SpeedOnly(make_env(surface="gravel", drive="rwd"))
