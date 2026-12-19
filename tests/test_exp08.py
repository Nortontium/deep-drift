"""exp08: follow Tavernini's line as fast as possible (progress reward)."""

import numpy as np
import pytest

from src.envs.cai import CaiDrift
from src.envs.tavernini.env import make_env
from src.reference import RWD_1M_PATH, load_reference
from src.reference.trajectory import Trajectory


def make(speed="progress", finish_bonus=0.0):
    env = make_env()
    ref = load_reference(RWD_1M_PATH)
    return CaiDrift(env, Trajectory(ref, env.unwrapped.track.centerline),
                    speed=speed, finish_bonus=finish_bonus)


def test_fine_reference_is_traced_every_metre_to_the_finish():
    ref = load_reference(RWD_1M_PATH)
    assert np.allclose(np.diff(ref.s), 1.0) and ref.s[-1] >= 91
    # paper: 55 km/h start, about 14 km/h at the slowest, peak slip > 50°
    assert ref.v[0] * 3.6 == pytest.approx(55, abs=1.5)
    assert ref.v.min() * 3.6 == pytest.approx(14, abs=1.5)
    assert np.degrees(-ref.beta).max() > 50


def test_progress_reward_is_metres_gained_on_the_line():
    env = make()
    env.reset()
    s0 = env.get_wrapper_attr("arc_length")()
    _, r, *_ = env.step(np.zeros(2))
    gained = env.get_wrapper_attr("arc_length")() - s0
    # 0.1 s at ≈ 15 m/s, on the line, straight: nearly all of it is paid
    assert gained == pytest.approx(1.53, abs=0.05)
    assert 0.9 * gained < r <= gained


def test_progress_reward_pays_for_going_faster_than_the_reference():
    env = make()
    env.reset()
    gk = env.unwrapped
    gk.x[0] *= 1.3                      # 30 % over the reference speed
    gk.x[3] = gk.x[4] = gk.x[0] / gk.params["r"]
    _, r_fast, *_ = env.step(np.zeros(2))
    env.reset()
    _, r_ref, *_ = env.step(np.zeros(2))
    assert r_fast > 1.25 * r_ref


def test_progress_reward_is_cut_off_the_line():
    env = make()
    env.reset()
    _, r_on, *_ = env.step(np.zeros(2))
    env.reset()
    env.unwrapped.x[12] = 3.0           # 3 m left of the line, parallel
    _, r_off, *_ = env.step(np.zeros(2))
    assert r_off < 0.8 * r_on


def test_only_a_straight_finish_pays_the_bonus():
    env = make(finish_bonus=10.0)
    env.reset()
    gk = env.unwrapped
    gk.x[11] = gk.finish_s - 0.05
    _, r, term, _, info = env.step(np.zeros(2))
    assert term and info["finished"] and r > 10.0
    env.reset()
    gk.x[11] = gk.finish_s - 0.05
    gk.x[1] = np.radians(20.0)          # crossing the line sideways
    _, r, term, _, info = env.step(np.zeros(2))
    assert term and info["bad_finish"] and r < 10.0


def test_exp08_env_and_folders():
    from experiments.exp08_min_time.config import (
        FINISH_BONUS, GAMMA, make_exp08_env, paths)
    env = make_exp08_env()
    assert env.speed == "progress" and env.finish_bonus == FINISH_BONUS > 0
    assert env.crash_penalty is None
    assert type(env.unwrapped).__name__ == "TaverniniEnv"
    assert GAMMA > 0.98
    assert paths("scratch")["models"].parts[-2] == "scratch"
    assert paths("warm")["models"].parts[-2] == "warm"


def test_warm_start_copies_weights_and_entropy(tmp_path):
    import torch
    from stable_baselines3 import SAC

    from src.training import train_sac
    env = make()
    donor = SAC("MlpPolicy", env, seed=1,
                policy_kwargs=dict(net_arch=[16, 16]))
    with torch.no_grad():
        donor.log_ent_coef.fill_(-3.0)
        for prm in donor.actor.parameters():
            prm.add_(0.5)
    donor.save(tmp_path / "donor")
    # 20 steps: below learning_starts, so nothing is updated after loading
    train_sac(make(), tmp_path / "logs", tmp_path / "models", 20, seed=0,
              net_arch=(16, 16), gamma=0.99,
              init_model=tmp_path / "donor.zip")
    run = SAC.load(tmp_path / "models" / "sac_seed0_final.zip")
    assert run.gamma == 0.99
    assert run.log_ent_coef.item() == pytest.approx(-3.0)
    for a, b in zip(run.actor.parameters(), donor.actor.parameters()):
        assert torch.allclose(a, b)
