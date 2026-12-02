"""Delay profiling: break a policy's per-step latency into stages.

Interviewers love to ask whether you can profile a robot policy as
``camera -> encoder -> inference -> control``. :class:`StagedPolicy` wraps any
:class:`~embodiedkit.policy.Policy` and records those stage timings without
changing its behaviour.
"""
from __future__ import annotations

import time

import numpy as np

from .policy import Observation, Policy


class StagedPolicy(Policy):
    """Wrap a policy and record per-stage latency (milliseconds).

    Args:
        inner: the real policy; its ``predict`` cost is the ``inference`` stage.
        stage_delays_ms: simulated sensor / encoder / control overhead.
    """

    def __init__(
        self,
        inner: Policy,
        stage_delays_ms: dict[str, float] | None = None,
    ) -> None:
        self.inner = inner
        self.action_dim = getattr(inner, "action_dim", 2)
        self._delays = stage_delays_ms or {"perception": 0.8, "encoder": 3.0, "control": 0.5}
        self.stage_names = ["perception", "encoder", "inference", "control"]
        self.stage_history: dict[str, list[float]] = {s: [] for s in self.stage_names}
        self.last_stages: dict[str, float] = {}

    def reset(self, **kwargs) -> None:
        if hasattr(self.inner, "reset"):
            self.inner.reset(**kwargs)

    def predict(self, obs: Observation) -> np.ndarray:
        stages: dict[str, float] = {}
        for name in ("perception", "encoder"):
            stages[name] = self._sleep(self._delays.get(name, 0.0))
        t0 = time.perf_counter()
        action = self.inner.predict(obs)
        stages["inference"] = (time.perf_counter() - t0) * 1e3
        stages["control"] = self._sleep(self._delays.get("control", 0.0))
        self.last_stages = stages
        for k, v in stages.items():
            self.stage_history[k].append(v)
        return action

    @staticmethod
    def _sleep(ms: float) -> float:
        t0 = time.perf_counter()
        if ms > 0:
            time.sleep(ms / 1e3)
        return (time.perf_counter() - t0) * 1e3
