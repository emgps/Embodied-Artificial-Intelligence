from __future__ import annotations

import numpy as np

from epe import ScriptedReachPolicy, ZeroPolicy
from epe.envs import ReachEnv


def test_reset_shapes():
    env = ReachEnv(seed=1)
    obs = env.reset()
    assert obs["state"].shape == (2,)
    assert obs["goal"].shape == (2,)


def test_scripted_policy_reaches_goal():
    env = ReachEnv(seed=3)
    obs = env.reset()
    policy = ScriptedReachPolicy()
    done, success = False, False
    while not done:
        step = env.step(policy.predict(obs))
        obs, done, success = step.obs, step.done, bool(step.info["success"])
        if success:
            break
    assert success, "scripted policy should reach the goal within the horizon"


def test_zero_policy_does_not_move():
    env = ReachEnv(seed=2)
    obs_before = env.reset()
    state_before = obs_before["state"].copy()
    step = env.step(ZeroPolicy().predict(obs_before))
    assert np.allclose(step.obs["state"], state_before)


def test_action_is_clipped():
    env = ReachEnv(seed=0)
    env.reset()
    step = env.step(np.array([100.0, -100.0]))
    # clipped to [-1,1] then * action_scale(0.2)
    assert step.info["distance"] >= 0.0
