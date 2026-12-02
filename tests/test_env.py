from __future__ import annotations

import numpy as np

from embodiedkit import ENVS, POLICIES, MockVLA
from embodiedkit.env import ReachEnv, StepResult


def test_reset_shapes():
    env = ReachEnv(seed=1)
    obs = env.reset()
    assert obs["state"].shape == (2,)
    assert obs["goal"].shape == (2,)


def test_scripted_policy_reaches_goal():
    env = ReachEnv(seed=3)
    obs = env.reset()
    policy = POLICIES.get("scripted")()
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
    step = env.step(POLICIES.get("zero")().predict(obs_before))
    assert np.allclose(step.obs["state"], state_before)


def test_mock_vla_registered_and_reaches():
    assert "mock" in POLICIES
    env = ReachEnv(seed=4)
    obs = env.reset()
    policy = MockVLA(gain=1.0)
    done, success = False, False
    while not done:
        step = env.step(policy.predict(obs))
        obs, done, success = step.obs, step.done, bool(step.info["success"])
    assert success


def test_registries_expose_builtins():
    assert {"zero", "random", "scripted", "replay", "callable", "mock"} <= set(POLICIES.list())
    assert "reach" in ENVS


def test_reach_registered_in_envs():
    env = ENVS.get("reach")(seed=0)
    out: StepResult = env.step(np.zeros(2))
    assert set(out.obs) == {"state", "goal"}
