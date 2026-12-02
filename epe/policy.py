"""策略接口与若干 CPU 可跑的内置策略。

`Policy` 是所有策略的统一入口：只要实现 `predict(obs) -> action`，任何
VLA / 模仿学习 / 强化学习策略都可以接入本框架（见 README 的接入指南）。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Mapping

import numpy as np

Observation = Mapping[str, np.ndarray]


class Policy(ABC):
    """策略基类。

    子类需实现 `predict(obs)`，返回形状为 (action_dim,) 的动作向量。
    """

    action_dim: int = 2

    def reset(self, **kwargs) -> None:  # noqa: D401 - 可选钩子
        """每个 episode 开始时调用，用于清空内部状态（如动作队列）。"""

    @abstractmethod
    def predict(self, obs: Observation) -> np.ndarray:
        """根据观测输出动作。obs 为字典，至少包含 ``state`` 与 ``goal``。"""


class ZeroPolicy(Policy):
    """始终输出零动作，作为最弱基线。"""

    def __init__(self, action_dim: int = 2) -> None:
        self.action_dim = action_dim

    def predict(self, obs: Observation) -> np.ndarray:
        return np.zeros(self.action_dim, dtype=np.float64)


class RandomPolicy(Policy):
    """在 [-1, 1]^action_dim 上均匀随机的基线策略。"""

    def __init__(self, action_dim: int = 2, seed: int = 0) -> None:
        self.action_dim = action_dim
        self._rng = np.random.default_rng(seed)

    def reset(self, **kwargs) -> None:
        # 不重置随机种子，保证跨 episode 的随机性可复现（整段 evaluated 序列固定）。
        pass

    def predict(self, obs: Observation) -> np.ndarray:
        return self._rng.uniform(-1.0, 1.0, size=self.action_dim)


class ScriptedReachPolicy(Policy):
    """一个无须训练的启发式「专家」策略：朝目标方向做比例控制。

    用途：
      - 作为成功率接近 100% 的参考策略，验证评测链路正确；
      - 作为离线数据集的「ground-truth 动作」来源（行为克隆的教师）。
    """

    def __init__(self, action_dim: int = 2, gain: float = 1.0, max_step: float = 1.0) -> None:
        self.action_dim = action_dim
        self.gain = gain
        self.max_step = max_step

    def predict(self, obs: Observation) -> np.ndarray:
        state = np.asarray(obs["state"], dtype=np.float64)
        goal = np.asarray(obs["goal"], dtype=np.float64)
        delta = goal - state
        # 归一化到 max_step 以内，模拟有界速度控制
        norm = np.linalg.norm(delta)
        if norm > 1e-8:
            delta = delta / norm * min(norm * self.gain, self.max_step)
        action = np.zeros(self.action_dim, dtype=np.float64)
        action[: delta.shape[0]] = delta[: action.shape[0]]
        return action


class ReplayPolicy(Policy):
    """按顺序回放一段录制好的动作序列。

    常用于验证评测管线在已知输入下的确定性，或复现某次失败 rollout。
    """

    def __init__(self, actions: np.ndarray) -> None:
        self._actions = np.asarray(actions, dtype=np.float64)
        if self._actions.ndim != 2:
            raise ValueError("actions must be 2-D of shape (T, action_dim)")
        self.action_dim = self._actions.shape[1]
        self._t = 0

    def reset(self, **kwargs) -> None:
        self._t = 0

    def predict(self, obs: Observation) -> np.ndarray:
        idx = min(self._t, len(self._actions) - 1)
        self._t += 1
        return self._actions[idx].copy()
