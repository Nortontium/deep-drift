"""Cai et al. 2020 drift wrapper, adapted to the hairpin."""

import numpy as np

from src.envs.cai import CaiDrift, angle_reward, cai_reward
from src.envs.hairpin import make_env
from src.reference import load_reference
from src.reference.trajectory import Trajectory


def make():
    env = make_env()
    return CaiDrift(env, Trajectory(load_reference(),
                                    env.unwrapped.track.centerline))


def test_angle_reward_matches_cai_eq6():
    assert angle_reward(0.0) == 1.0
    assert np.isclose(angle_reward(10.0), np.exp(-1.0))
    assert angle_reward(120.0) < 0 and angle_reward(-120.0) < 0
    assert np.isclose(angle_reward(30.0), angle_reward(-30.0))


def test_overspeed_pays_no_more_than_reference_speed():
    at_ref = cai_reward(0.0, 0.0, 0.0, v=10.0, v_ref=10.0)
    faster = cai_reward(0.0, 0.0, 0.0, v=15.0, v_ref=10.0)
    assert faster < at_ref


def test_far_too_slow_is_halved():
    slow = cai_reward(0.0, 0.0, 0.0, v=4.9, v_ref=10.0)
    just_ok = cai_reward(0.0, 0.0, 0.0, v=5.1, v_ref=10.0)
    assert slow < 0.6 * just_ok


def test_observation_has_cai_size():
    env = make()
    obs, _ = env.reset()
    assert obs.shape == (42,) and env.observation_space.shape == (42,)
    assert np.all(np.abs(obs) <= 1.0)


def test_start_is_on_the_reference():
    env = make()
    env.reset()
    assert abs(env.errors["e_y"]) < 0.3
    assert abs(np.degrees(env.errors["e_psi"])) < 3.0


def test_left_of_the_line_targets_a_heading_to_the_right():
    env = make()
    env.reset(options={"state": [-2.0, 0.0, 0.0, 55 / 3.6, np.pi / 2,
                                 0.0, 0.0]})
    assert env.errors["e_y"] > 1.5
    assert env.errors["psi_d"] < env.errors["psi_ref"]


def test_actions_are_smoothed_and_steering_limited():
    env = make()
    env.reset()
    env.step(np.array([1.0, 0.0]))
    assert np.isclose(env.executed[0], 0.1 * 0.8)     # K1 * limit * a_net
    env.reset()
    assert np.allclose(env.executed, 0.0)


def test_furthest_reference_point_is_not_clipped():
    env = make()
    obs, _ = env.reset()
    ahead = obs[12:].reshape(10, 3)
    assert np.all(np.abs(ahead[:, :2]) < 0.95)   # 30 m ahead fits the scale


def test_exp07_env_uses_the_chosen_reference():
    from experiments.exp07_cai_reference.config import make_cai_env, paths
    easy, paper = make_cai_env("easy"), make_cai_env("paper")
    assert np.isclose(np.degrees(np.abs(easy.tr.beta).max()), 30.0)
    assert np.degrees(np.abs(paper.tr.beta).max()) > 50.0
    assert paths("easy")["models"] != paths("paper")["models"]


def test_spinning_past_90_degrees_ends_the_episode():
    env = make()
    env.reset()
    beta = -np.radians(120)               # sliding with the rear far out
    gk = env.unwrapped
    gk.sim.agents[0].state[6] = beta      # slip angle state
    _, r, term, _, info = env.step(np.array([0.0, 0.0]))
    assert term and info["spun"]


def test_normal_drift_does_not_end_the_episode():
    env = make()
    env.reset()
    env.unwrapped.sim.agents[0].state[6] = -np.radians(40)
    _, _, term, _, info = env.step(np.array([0.0, 0.0]))
    assert not term and not info["spun"]


def test_cai_speed_reward_pays_for_going_faster():
    at_ref = cai_reward(0.0, 0.0, 0.0, v=10.0, v_ref=10.0, speed="cai")
    faster = cai_reward(0.0, 0.0, 0.0, v=15.0, v_ref=10.0, speed="cai")
    assert np.isclose(faster, 1.5 * at_ref)          # r = v * (...), uncapped


def test_exp07_speed_variant_has_its_own_folder():
    from experiments.exp07_cai_reference.config import make_cai_env, paths
    assert make_cai_env("easy", speed="cai").speed == "cai"
    assert paths("easy", "cai")["models"] != paths("easy")["models"]


def make_bonus():
    env = make_env()
    return CaiDrift(env, Trajectory(load_reference(),
                                    env.unwrapped.track.centerline),
                    speed="cai", crash_penalty=-300.0, finish_bonus=300.0)


def test_spin_costs_the_crash_penalty():
    env = make_bonus()
    env.reset()
    env.unwrapped.sim.agents[0].state[6] = -np.radians(120)
    _, r, term, _, _ = env.step(np.array([0.0, 0.0]))
    assert term and r == -300.0


def test_leaving_the_track_costs_the_crash_penalty():
    env = make_bonus()
    # 4.9 m left of the centreline, heading out of the road at speed
    env.reset(options={"state": [-4.9, 5.0, 0.0, 15.0, np.pi / 2 + 1.2,
                                 0.0, 0.0]})
    for _ in range(5):
        _, r, term, _, info = env.step(np.array([0.0, 0.0]))
        if term:
            break
    assert term and not info.get("finished") and r == -300.0


def test_reaching_the_finish_pays_the_bonus():
    env = make_bonus()
    # on the exit straight just before the finish line, heading south
    env.reset(options={"state": [-20.0, 1.0, 0.0, 10.0, -np.pi / 2,
                                 0.0, 0.0]})
    for _ in range(5):
        _, r, term, _, info = env.step(np.array([0.0, 0.0]))
        if term:
            break
    assert info["finished"] and r > 300.0


def test_without_penalty_and_bonus_nothing_changes():
    env = make()
    env.reset()
    env.unwrapped.sim.agents[0].state[6] = -np.radians(120)
    _, r, term, _, _ = env.step(np.array([0.0, 0.0]))
    assert term and r != -300.0


def test_exp07_bonus_variant():
    from experiments.exp07_cai_reference.config import make_cai_env, paths
    env = make_cai_env("easy", speed="cai_bonus")
    assert env.speed == "cai" and env.crash_penalty == -300.0
    assert paths("easy", "cai_bonus")["models"].parts[-2] == "easy_cai_speed_bonus"
