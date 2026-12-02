from __future__ import annotations

import numpy as np

from embodiedkit import Episode, EpisodeDataset, ReachEnv
from embodiedkit.policy import ScriptedReachPolicy


def _dataset(seed: int = 0, n: int = 4) -> EpisodeDataset:
    return EpisodeDataset.from_policy(ReachEnv(seed=seed), ScriptedReachPolicy(), num_episodes=n)


def test_from_policy_and_validate():
    dataset = _dataset()
    assert len(dataset) == 4
    assert dataset.num_transitions > 0
    assert dataset.validate() == []


def test_flatten_shapes():
    dataset = _dataset(seed=1, n=3)
    obs, actions = dataset.flatten()
    assert obs["state"].shape[1] == 2
    assert actions.shape[1] == 2
    assert obs["state"].shape[0] == actions.shape[0]


def test_observation_keys_and_action_dim():
    dataset = _dataset(seed=2, n=2)
    assert dataset.observation_keys == ["goal", "state"]
    assert dataset.action_dim == 2


def test_stats_report():
    stats = _dataset(seed=3, n=3).stats()
    assert stats["num_episodes"] == 3
    assert stats["num_transitions"] > 0
    assert set(stats["observation_stats"]) == {"state", "goal"}
    assert stats["episode_len_min"] <= stats["episode_len_max"]


def test_validate_flags_bad_length():
    good = _dataset(seed=0, n=1)
    bad = EpisodeDataset(
        [
            Episode(
                observations={"state": np.zeros((5, 2)), "goal": np.zeros((5, 2))},
                actions=np.zeros((4, 2)),  # length mismatch on purpose
            )
        ]
    )
    assert good.validate() == []
    problems = bad.validate()
    assert any("length" in p for p in problems)


def test_validate_flags_nonfinite():
    bad = EpisodeDataset([Episode(observations={"state": np.zeros((2, 2))}, actions=np.array([[np.nan, 0.0], [0.0, 0.0]]))])
    assert any("NaN" in p for p in bad.validate())
