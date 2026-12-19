"""Shared settings for exp07 training and evaluation.

Two references: "easy" (the paper's manoeuvre made milder: peak slip
30°, slowest ≈ 11 km/h, line 75 % as far inside; see easy_reference) and
"paper" (Tavernini Fig. 9 as read). Each has its own results folder.
"""

from pathlib import Path

from src.envs.cai import CaiDrift
from src.envs.hairpin import make_env
from src.envs.tavernini.env import make_env as make_tavernini_env
from src.reference import easy_reference, load_reference
from src.reference.trajectory import Trajectory

REFERENCES = ("easy", "paper")
OUT = Path("results/exp07_cai_reference")

# Cai et al. 2020, Fig. 6 and Sec. IV-A
NET_ARCH = dict(pi=[512, 256], qf=[256, 256])
BATCH_SIZE = 512


# capped: our default (speed factor capped at the target, speed term)
# cai: Cai's uncapped speed factor v
# cai_bonus: Cai's speed factor plus -300 for crash/spin, +300 for finish
SPEED_REWARDS = ("capped", "cai", "cai_bonus")
# gymkhana: Gym-Khana's single-track drift model (all runs before 12/2026)
# tavernini: Tavernini's own car model, src/envs/tavernini/
PHYSICS = ("gymkhana", "tavernini")
CRASH_PENALTY, FINISH_BONUS = -300.0, 300.0


def paths(reference, speed="capped", physics="gymkhana"):
    """Results folder per reference, speed reward and physics, e.g.
    results/exp07_cai_reference/easy_cai_speed_bonus/ or
    results/exp07_cai_reference/paper_tavernini_model/."""
    suffix = {"capped": "", "cai": "_cai_speed",
              "cai_bonus": "_cai_speed_bonus"}[speed]
    if physics == "tavernini":
        suffix += "_tavernini_model"
    out = OUT / f"{reference}{suffix}"
    return {"models": out / "models", "logs": out / "logs",
            "figures": out / "figures", "gifs": out / "gifs"}


def get_reference(reference):
    ref = load_reference()
    return easy_reference(ref) if reference == "easy" else ref


def make_cai_env(reference="easy", speed="capped", physics="gymkhana"):
    """Paper's hairpin (gravel, RWD, 55 km/h start); Cai's state, reward
    and action smoothing around the chosen reference trajectory."""
    make = make_tavernini_env if physics == "tavernini" else make_env
    env = make(surface="gravel", drive="rwd")
    bonus = speed == "cai_bonus"
    return CaiDrift(env, Trajectory(get_reference(reference),
                                    env.unwrapped.track.centerline),
                    speed="cai" if bonus else speed,
                    crash_penalty=CRASH_PENALTY if bonus else None,
                    finish_bonus=FINISH_BONUS if bonus else 0.0)
