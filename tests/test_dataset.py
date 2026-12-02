from __future__ import annotations

from epe import ScriptedReachPolicy
from epe.dataset import EpisodeDataset
from epe.envs import ReachEnv


def test_from_policy_and_validate():
    dataset = EpisodeDataset.from_policy(ReachEnv(seed=0), ScriptedReachPolicy(), num_episodes=4)
    assert len(dataset) == 4
    assert dataset.num_transitions > 0
    assert dataset.validate() == []


def test_flatten_shapes():
    dataset = EpisodeDataset.from_policy(ReachEnv(seed=1), ScriptedReachPolicy(), num_episodes=3)
    obs, actions = dataset.flatten()
    assert obs["state"].shape[1] == 2
    assert actions.shape[1] == 2
    assert obs["state"].shape[0] == actions.shape[0]


def test_save_load_roundtrip(tmp_path):
    dataset = EpisodeDataset.from_policy(ReachEnv(seed=2), ScriptedReachPolicy(), num_episodes=3)
    path = tmp_path / "data.npz"
    dataset.save(path)
    loaded = EpisodeDataset.load(path)
    assert len(loaded) == len(dataset)
    obs_a, act_a = dataset.flatten()
    obs_b, act_b = loaded.flatten()
    assert (obs_a["state"] == obs_b["state"]).all()
    assert (act_a == act_b).all()
