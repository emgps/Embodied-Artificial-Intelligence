"""延迟剖析：把「相机 -> 编码 -> 推理 -> 控制」各阶段耗时拆开统计。

面试常追问的一点就是：能否在真机/仿真里做一次分段延迟剖析。`StagedPolicy`
通过包装任意 `Policy`，在不改变其行为的条件下记录各阶段耗时。
"""
from __future__ import annotations

import time

import numpy as np

from .policy import Observation, Policy

DEFAULT_STAGES = ("perception", "encoder", "inference", "control")


class StagedPolicy(Policy):
    """包装一个策略，记录各阶段延迟（毫秒）。

    Args:
        inner: 被包装的真实策略，其 `predict` 耗时被记为 ``inference`` 阶段。
        stage_delays_ms: 其余阶段模拟耗时（默认给传感器/编码/控制一点开销）。
    """

    def __init__(
        self,
        inner: Policy,
        stage_delays_ms: dict[str, float] | None = None,
    ) -> None:
        self.inner = inner
        self.action_dim = getattr(inner, "action_dim", 2)
        delays = stage_delays_ms or {"perception": 0.8, "encoder": 3.0, "control": 0.5}
        self._delays = delays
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
