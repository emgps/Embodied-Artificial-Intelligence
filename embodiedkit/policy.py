"""Policy interface and CPU-runnable built-in policies.

Any policy — a VLA model, an imitation-learning checkpoint, an RL agent — just
needs to implement ``predict(obs) -> action`` to be evaluated by this toolkit.
See ``embodiedkit.models`` for adapters to real VLA models.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable, Mapping

import numpy as np

from .registry import Registry

Observation = Mapping[str, np.ndarray]

POLICIES: Registry[type["Policy"]] = Registry("policy")


class Policy(ABC):
    """Base class for policies.

    Subclasses implement :meth:`predict` and may override :meth:`reset` to clear
    per-episode state (e.g. an action queue).
    """

    action_dim: int = 2

    def reset(self, **kwargs) -> None:
        """Called at the start of every episode."""

    @abstractmethod
    def predict(self, obs: Observation) -> np.ndarray:
        """Return an action vector given an observation dict."""


@POLICIES.register("zero")
class ZeroPolicy(Policy):
    """Always outputs a zero action (weakest baseline)."""

    def __init__(self, action_dim: int = 2) -> None:
        self.action_dim = action_dim

    def predict(self, obs: Observation) -> np.ndarray:
        return np.zeros(self.action_dim, dtype=np.float64)


@POLICIES.register("random")
class RandomPolicy(Policy):
    """Uniform-random actions in [-1, 1]^action_dim."""

    def __init__(self, action_dim: int = 2, seed: int = 0) -> None:
        self.action_dim = action_dim
        self._rng = np.random.default_rng(seed)

    def predict(self, obs: Observation) -> np.ndarray:
        return self._rng.uniform(-1.0, 1.0, size=self.action_dim)


@POLICIES.register("scripted")
class ScriptedReachPolicy(Policy):
    """Training-free heuristic "expert" that performs proportional control.

    Used as a near-100%-success reference policy and as the behaviour-cloning
    teacher for generating offline datasets.
    """

    def __init__(self, action_dim: int = 2, gain: float = 1.0, max_step: float = 1.0) -> None:
        self.action_dim = action_dim
        self.gain = gain
        self.max_step = max_step

    def predict(self, obs: Observation) -> np.ndarray:
        state = np.asarray(obs["state"], dtype=np.float64)
        goal = np.asarray(obs["goal"], dtype=np.float64)
        delta = goal - state
        norm = float(np.linalg.norm(delta))
        if norm > 1e-8:
            delta = delta / norm * min(norm * self.gain, self.max_step)
        action = np.zeros(self.action_dim, dtype=np.float64)
        action[: delta.shape[0]] = delta[: action.shape[0]]
        return action


@POLICIES.register("replay")
class ReplayPolicy(Policy):
    """Replays a recorded action sequence in order (for determinism tests)."""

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


@POLICIES.register("callable")
class CallablePolicy(Policy):
    """Wrap a plain ``fn(obs) -> action`` callable as a Policy."""

    def __init__(self, fn: Callable[[Observation], np.ndarray], action_dim: int = 2) -> None:
        self._fn = fn
        self.action_dim = action_dim

    def predict(self, obs: Observation) -> np.ndarray:
        return np.asarray(self._fn(obs), dtype=np.float64)
