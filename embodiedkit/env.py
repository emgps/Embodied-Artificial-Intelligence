"""Environments.

A tiny, deterministic 2D reaching task is bundled so the whole evaluation
pipeline runs on CPU with zero heavy dependencies. Real benchmarks
(LIBERO / ManiSkill / SimplerEnv / RoboCasa) are plugged in by implementing the
same ``reset``/``step`` contract — see README.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .registry import Registry


@dataclass
class StepResult:
    obs: dict[str, np.ndarray]
    reward: float
    done: bool
    info: dict = field(default_factory=dict)


ENVS: Registry[type] = Registry("env")


@ENVS.register("reach")
class ReachEnv:
    """Move an end-effector from a random start to a random goal.

    obs:  {"state": (2,), "goal": (2,)}
    action: (2,) delta, clipped to [-1, 1] then scaled by ``action_scale``.
    success: final distance to goal < ``tol``.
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

    def reset(self, **kwargs) -> dict[str, np.ndarray]:
        self._state = self._rng.uniform(-self.bounds, self.bounds, size=2)
        self._goal = self._rng.uniform(-self.bounds, self.bounds, size=2)
        self._t = 0
        return self._obs()

    def step(self, action: np.ndarray) -> StepResult:
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self._state = self._state + a[:2] * self.action_scale
        self._t += 1
        dist = float(np.linalg.norm(self._goal - self._state))
        success = dist < self.tol
        done = success or self._t >= self.horizon
        return StepResult(self._obs(), -dist, done, {"distance": dist, "success": success})

    def _obs(self) -> dict[str, np.ndarray]:
        return {"state": self._state.copy(), "goal": self._goal.copy()}
