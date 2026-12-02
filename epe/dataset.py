"""离线数据集：用于「离线评测」层（action MSE / NLL）与行为克隆。

数据以 (observation, action) 序列形式保存，支持 .npz 读写与合法性校验。
真实场景可用它承载 DROID / Open X-Embodiment / LeRobot 导出的子集。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Episode:
    states: np.ndarray  # (T, state_dim)
    goals: np.ndarray   # (T, goal_dim)
    actions: np.ndarray  # (T, action_dim)

    def __len__(self) -> int:
        return int(self.actions.shape[0])


class EpisodeDataset:
    """一组 episode 的容器，提供扁平化访问与合法性校验。"""

    def __init__(self, episodes: list[Episode]) -> None:
        self.episodes = episodes

    def __len__(self) -> int:
        return len(self.episodes)

    @property
    def num_transitions(self) -> int:
        return int(sum(len(e) for e in self.episodes))

    def flatten(self) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """返回 (obs, actions)，obs={"state": (N,D), "goal": (N,D)}。"""
        if not self.episodes:
            raise ValueError("empty dataset")
        states = np.concatenate([e.states for e in self.episodes], axis=0)
        goals = np.concatenate([e.goals for e in self.episodes], axis=0)
        actions = np.concatenate([e.actions for e in self.episodes], axis=0)
        return {"state": states, "goal": goals}, actions

    def validate(self) -> list[str]:
        """返回校验问题列表（空表示通过）。对应数据管线的质量门禁。"""
        problems: list[str] = []
        if not self.episodes:
            problems.append("dataset has no episodes")
        for i, e in enumerate(self.episodes):
            if not (len(e.states) == len(e.goals) == len(e.actions)):
                problems.append(f"episode {i}: length mismatch {len(e.states)}/{len(e.goals)}/{len(e.actions)}")
            if not np.all(np.isfinite(e.states)) or not np.all(np.isfinite(e.actions)):
                problems.append(f"episode {i}: contains NaN/Inf")
        return problems

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            num_episodes=np.array([len(self.episodes)]),
            **{
                f"ep{i}_{k}": getattr(e, k)
                for i, e in enumerate(self.episodes)
                for k in ("states", "goals", "actions")
            },
        )

    @classmethod
    def load(cls, path: str | Path) -> "EpisodeDataset":
        data = np.load(path)
        n = int(data["num_episodes"][0])
        episodes = [
            Episode(states=data[f"ep{i}_states"], goals=data[f"ep{i}_goals"], actions=data[f"ep{i}_actions"])
            for i in range(n)
        ]
        return cls(episodes)

    @classmethod
    def from_policy(cls, env, policy, num_episodes: int) -> "EpisodeDataset":
        """用某个策略在环境里采集数据（模拟遥操作/专家演示采集）。"""
        episodes: list[Episode] = []
        for _ in range(num_episodes):
            obs = env.reset()
            policy.reset()
            states, goals, actions = [], [], []
            done = False
            while not done:
                action = policy.predict(obs)
                states.append(np.asarray(obs["state"]))
                goals.append(np.asarray(obs["goal"]))
                actions.append(action)
                step = env.step(action)
                obs, done = step.obs, step.done
            episodes.append(Episode(np.array(states), np.array(goals), np.array(actions)))
        return cls(episodes)
