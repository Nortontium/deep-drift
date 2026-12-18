"""Shared settings for exp07 training and evaluation.

Two references: "easy" (the paper's manoeuvre made milder: peak slip
30°, slowest ≈ 11 km/h, line 75 % as far inside; see easy_reference) and
"paper" (Tavernini Fig. 9 as read). Each has its own results folder.
"""

from pathlib import Path

from src.envs.cai import CaiDrift
from src.envs.hairpin import make_env
from src.reference import easy_reference, load_reference
from src.reference.trajectory import Trajectory

REFERENCES = ("easy", "paper")
OUT = Path("results/exp07_cai_reference")

# Cai et al. 2020, Fig. 6 and Sec. IV-A
NET_ARCH = dict(pi=[512, 256], qf=[256, 256])
BATCH_SIZE = 512


SPEED_REWARDS = ("capped", "cai")


def paths(reference, speed="capped"):
    """Results folder per reference; Cai's uncapped speed reward gets its
    own (e.g. results/exp07_cai_reference/easy_cai_speed/)."""
    out = OUT / (reference if speed == "capped" else f"{reference}_cai_speed")
    return {"models": out / "models", "logs": out / "logs",
            "figures": out / "figures", "gifs": out / "gifs"}


def get_reference(reference):
    ref = load_reference()
    return easy_reference(ref) if reference == "easy" else ref


def make_cai_env(reference="easy", speed="capped"):
    """Paper's hairpin (gravel, RWD, 55 km/h start); Cai's state, reward
    and action smoothing around the chosen reference trajectory."""
    env = make_env(surface="gravel", drive="rwd")
    return CaiDrift(env, Trajectory(get_reference(reference),
                                    env.unwrapped.track.centerline),
                    speed=speed)
