"""Evaluation metrics: success rate, action error, likelihood and latency.

These map onto the three layers of embodied evaluation:
  - offline metrics: action MSE / NLL
  - task metrics: task success rate
  - system metrics: end-to-end and per-stage latency
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

ArrayLike = np.ndarray | Sequence[float]


def success_rate(successes: Sequence[bool]) -> float:
    """Fraction of successful episodes."""
    if len(successes) == 0:
        return float("nan")
    return float(np.mean(np.asarray(successes, dtype=np.float64)))


def action_mse(pred: ArrayLike, gt: ArrayLike) -> float:
    """Mean squared error between predicted and ground-truth actions."""
    p = np.asarray(pred, dtype=np.float64)
    g = np.asarray(gt, dtype=np.float64)
    if p.shape != g.shape:
        raise ValueError(f"shape mismatch: pred{p.shape} vs gt{g.shape}")
    if p.size == 0:
        return float("nan")
    return float(np.mean((p - g) ** 2))


def action_nll(pred: ArrayLike, gt: ArrayLike, sigma: float = 1.0) -> float:
    """Negative log-likelihood under an isotropic Gaussian with std ``sigma``."""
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
    """Latency statistics (ms): mean / p50 / p90 / p95 / max / min / std."""
    t = np.asarray(times_ms, dtype=np.float64)
    keys = ("mean", "p50", "p90", "p95", "max", "min", "std")
    if t.size == 0:
        return {k: float("nan") for k in keys}
    return {
        "mean": float(np.mean(t)),
        "p50": float(np.percentile(t, 50)),
        "p90": float(np.percentile(t, 90)),
        "p95": float(np.percentile(t, 95)),
        "max": float(np.max(t)),
        "min": float(np.min(t)),
        "std": float(np.std(t)),
    }
