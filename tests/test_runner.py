from __future__ import annotations

import numpy as np

from embodiedkit import (
    EpisodeDataset,
    RandomPolicy,
    ReachEnv,
    ReplayPolicy,
    ScriptedReachPolicy,
    StagedPolicy,
    evaluate,
    evaluate_offline,
)


def test_evaluate_scripted_high_success():
    result = evaluate(ScriptedReachPolicy(), ReachEnv(seed=5), num_episodes=20)
    assert result.success_rate >= 0.95
    assert result.num_episodes == 20
    assert result.latency["mean"] > 0
    assert result.to_dict()["policy"] == "ScriptedReachPolicy"


def test_evaluate_random_low_success():
    result = evaluate(RandomPolicy(seed=0), ReachEnv(seed=5), num_episodes=20)
    assert result.success_rate <= 0.2


def test_staged_policy_reports_stage_latency():
    policy = StagedPolicy(RandomPolicy(seed=0), stage_delays_ms={"perception": 0.0, "encoder": 0.0, "control": 0.0})
    result = evaluate(policy, ReachEnv(seed=1), num_episodes=3)
    assert set(result.stage_latency) == {"perception", "encoder", "inference", "control"}


def test_replay_policy_order():
    actions = np.array([[0.1, 0.2], [0.3, 0.4]])
    p = ReplayPolicy(actions)
    obs = {"state": np.zeros(2), "goal": np.ones(2)}
    assert np.allclose(p.predict(obs), [0.1, 0.2])
    assert np.allclose(p.predict(obs), [0.3, 0.4])
    # past the end it holds the last frame
    assert np.allclose(p.predict(obs), [0.3, 0.4])


def test_offline_mse_perfect_teacher():
    env = ReachEnv(seed=7)
    dataset = EpisodeDataset.from_policy(env, ScriptedReachPolicy(), num_episodes=5)
    metrics = evaluate_offline(ScriptedReachPolicy(), dataset)
    assert metrics["action_mse"] < 1e-9


def test_evaluate_respects_max_steps():
    class NeverDoneEnv(ReachEnv):
        def step(self, action):
            out = super().step(action)
            out.done = False
            return out

    result = evaluate(ScriptedReachPolicy(), NeverDoneEnv(seed=0), num_episodes=2, max_steps=10)
    assert all(e.steps == 10 for e in result.episodes)
