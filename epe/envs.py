"""一个极简、确定性的 2D 到达任务环境（CPU、仅 NumPy）。

它是本框架的「Demo 基准」：用来零成本验证评测链路是否打通。
真实实验请把 `ReachEnv` 替换为 LIBERO / ManiSkill / SimplerEnv 等基准
（见 README「接入真实基准」），`Policy` 接口保持不变。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class StepResult:
    obs: dict[str, np.ndarray]
    reward: float
    done: bool
    info: dict = field(default_factory=dict)


class ReachEnv:
    """把末端从起点移动到目标点的经典到达任务。

    观测: {"state": (2,), "goal": (2,)}
    动作: (2,) 位移增量，被裁剪到 [-1, 1] 后乘以 ``action_scale``。
    成功: 终止时末端与目标距离 < ``tol``。
    """

    def __init__(
        self,
        horizon: int = 40,
        tol: float = 0.1,
        action_scale: float = 0.2,
        bounds: float = 1.0,
        seed: int = 0,
    ) -> None:
        self.horizon = int(horizon)
        self.tol = float(tol)
        self.action_scale = float(action_scale)
        self.bounds = float(bounds)
        self._rng = np.random.default_rng(seed)
        self._state = np.zeros(2, dtype=np.float64)
        self._goal = np.zeros(2, dtype=np.float64)
        self._t = 0

    @property
    def action_dim(self) -> int:
        return 2

    def reset(self) -> dict[str, np.ndarray]:
        self._state = self._rng.uniform(-self.bounds, self.bounds, size=2)
        self._goal = self._rng.uniform(-self.bounds, self.bounds, size=2)
        self._t = 0
        return self._obs()

    def step(self, action: np.ndarray) -> StepResult:
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self._state = self._state + a[:2] * self.action_scale
        self._t += 1
        dist = float(np.linalg.norm(self._goal - self._state))
        # 稠密奖励：越接近目标奖励越高
        reward = -dist
        success = dist < self.tol
        done = success or self._t >= self.horizon
        return StepResult(self._obs(), reward, done, {"distance": dist, "success": success})

    def _obs(self) -> dict[str, np.ndarray]:
        return {"state": self._state.copy(), "goal": self._goal.copy()}
