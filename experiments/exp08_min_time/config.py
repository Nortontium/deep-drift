"""Shared settings for exp08: follow Tavernini's optimal line as fast as
possible, on Tavernini's own car model.

Same as the exp07 Tavernini-physics run (Cai's state, tracking terms,
action smoothing, networks; spin limit 90°), except:
  - reward: metres gained along the road per step, scaled by Cai's
    line, heading and slip terms (src/envs/cai.py, progress_reward).
    No speed cap and no target speed: faster is always worth more.
  - finish bonus only for a straight finish (the paper's Table 3 rule,
    within the env's tolerances); a sideways finish ends without it
  - reference: Fig. 9 traced every 1 m (tools/digitise_fig9.py)
  - gamma 0.99 (≈ 10 s, the whole manoeuvre) instead of 0.98: with
    0.98 the progress lost by a crash a few seconds later barely counts,
    which is how Cai's uncapped speed reward failed in exp07
Two starts: "scratch" (fresh SAC) and "warm" (from exp07's best
Tavernini checkpoint, 9.73 s at 150k steps).
"""

from pathlib import Path

from src.envs.cai import CaiDrift
from src.envs.tavernini.env import make_env
from src.reference import RWD_1M_PATH, load_reference
from src.reference.trajectory import Trajectory

OUT = Path("results/exp08_min_time")
STARTS = ("scratch", "warm")
WARM_MODEL = Path("results/exp07_cai_reference/paper_tavernini_model/"
                  "models/sac_seed0_150000_steps.zip")

# as exp07 (Cai et al. 2020, Fig. 6 and Sec. IV-A)
NET_ARCH = dict(pi=[512, 256], qf=[256, 256])
BATCH_SIZE = 512
GAMMA = 0.99
# ≈ 10 m of progress, about 1 s of driving on the exit straight
FINISH_BONUS = 10.0


def paths(start):
    out = OUT / start
    return {"models": out / "models", "logs": out / "logs",
            "figures": out / "figures", "gifs": out / "gifs"}


def get_reference():
    return load_reference(RWD_1M_PATH)


def make_exp08_env():
    """Paper's hairpin on Tavernini's model (gravel, RWD, 55 km/h)."""
    env = make_env(surface="gravel", drive="rwd")
    return CaiDrift(env, Trajectory(get_reference(),
                                    env.unwrapped.track.centerline),
                    speed="progress", finish_bonus=FINISH_BONUS)
