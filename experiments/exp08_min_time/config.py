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

Run 2 (reward "floor"), after run 1 stayed at ≈ 10.1 s by braking early:
  - a one-sided speed term joins the tracking terms: it drops below the
    reference speed, never above (a floor, not a ceiling)
  - the straight-finish bonus grows by TIME_BONUS[1] per second under
    TIME_BONUS[0]: a direct reason to beat the reference
  - "warm" starts from run 1's warm final model (10.09 s, already
    finishes 99 % of runs), so it starts safe and is pushed faster
"""

from pathlib import Path

from src.envs.cai import CaiDrift
from src.envs.tavernini.env import make_env
from src.reference import RWD_1M_PATH, load_reference
from src.reference.trajectory import Trajectory

OUT = Path("results/exp08_min_time")
STARTS = ("scratch", "warm")
REWARDS = ("progress", "floor")
WARM_MODELS = {
    "progress": Path("results/exp07_cai_reference/paper_tavernini_model/"
                     "models/sac_seed0_150000_steps.zip"),
    "floor": Path("results/exp08_min_time/warm/models/sac_seed0_final.zip"),
}

# as exp07 (Cai et al. 2020, Fig. 6 and Sec. IV-A)
NET_ARCH = dict(pi=[512, 256], qf=[256, 256])
BATCH_SIZE = 512
GAMMA = 0.99
# ≈ 10 m of progress, about 1 s of driving on the exit straight
FINISH_BONUS = 10.0
# run 2: +20 per second under 11 s (run 1 finished in ≈ 10.1 s: +18;
# the paper's 9.215 s: +36)
TIME_BONUS = (11.0, 20.0)


def warm_model(reward="progress"):
    return WARM_MODELS[reward]


def paths(start, reward="progress"):
    """Run 1 in results/exp08_min_time/<start>/, run 2 in floor_<start>/."""
    out = OUT / (start if reward == "progress" else f"floor_{start}")
    return {"models": out / "models", "logs": out / "logs",
            "figures": out / "figures", "gifs": out / "gifs"}


def get_reference():
    return load_reference(RWD_1M_PATH)


def make_exp08_env(reward="progress"):
    """Paper's hairpin on Tavernini's model (gravel, RWD, 55 km/h)."""
    env = make_env(surface="gravel", drive="rwd")
    floor = reward == "floor"
    return CaiDrift(env, Trajectory(get_reference(),
                                    env.unwrapped.track.centerline),
                    speed="progress_floor" if floor else "progress",
                    finish_bonus=FINISH_BONUS,
                    time_bonus=TIME_BONUS if floor else None)
