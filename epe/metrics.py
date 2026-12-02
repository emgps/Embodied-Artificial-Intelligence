"""评测指标：成功率、动作误差、似然与延迟统计。

对应具身智能评测的「三层」中的指标层：
  - 离线指标：action MSE / NLL（负对数似然）
  - 仿真任务指标：task success rate
  - 系统指标：端到端延迟与分阶段延迟
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

ArrayLike = np.ndarray | Sequence[float]


def success_rate(successes: Sequence[bool]) -> float:
    """任务成功率。successes 为每个 episode 是否成功。"""
    if len(successes) == 0:
        return float("nan")
    return float(np.mean(np.asarray(successes, dtype=np.float64)))


def action_mse(pred: ArrayLike, gt: ArrayLike) -> float:
    """动作均方误差（lower is better）。

    输入形状可为 (N, D) 或 (N,)，按元素计算。
    """
    p = np.asarray(pred, dtype=np.float64)
    g = np.asarray(gt, dtype=np.float64)
    if p.shape != g.shape:
        raise ValueError(f"shape mismatch: pred{p.shape} vs gt{g.shape}")
    if p.size == 0:
        return float("nan")
    return float(np.mean((p - g) ** 2))


def action_nll(pred: ArrayLike, gt: ArrayLike, sigma: float = 1.0) -> float:
    """动作的负对数似然（假设各维独立高斯，标准差 sigma）。

    NLL = mean( 0.5*log(2*pi*sigma^2) + (gt - pred)^2 / (2*sigma^2) )
    """
    if sigma <= 0:
        raise ValueError("sigma must be > 0")
    p = np.asarray(pred, dtype=np.float64)
    g = np.asarray(gt, dtype=np.float64)
    if p.shape != g.shape:
        raise ValueError(f"shape mismatch: pred{p.shape} vs gt{g.shape}")
    if p.size == 0:
        return float("nan")
    const = 0.5 * np.log(2.0 * np.pi * sigma * sigma)
    return float(np.mean(const + (g - p) ** 2 / (2.0 * sigma * sigma)))


def latency_stats(times_ms: Sequence[float]) -> dict[str, float]:
    """延迟统计（单位毫秒）：mean / p50 / p90 / p95 / max / min / std。"""
    t = np.asarray(times_ms, dtype=np.float64)
    if t.size == 0:
        return {k: float("nan") for k in ("mean", "p50", "p90", "p95", "max", "min", "std")}
    return {
        "mean": float(np.mean(t)),
        "p50": float(np.percentile(t, 50)),
        "p90": float(np.percentile(t, 90)),
        "p95": float(np.percentile(t, 95)),
        "max": float(np.max(t)),
        "min": float(np.min(t)),
        "std": float(np.std(t)),
    }
