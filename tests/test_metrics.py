from __future__ import annotations

import math

import numpy as np

from embodiedkit import metrics


def test_success_rate_basic():
    assert metrics.success_rate([True, True, False]) == 2 / 3
    assert metrics.success_rate([True, True]) == 1.0
    assert math.isnan(metrics.success_rate([]))


def test_action_mse_known_value():
    pred = np.array([[0.0, 0.0], [1.0, 1.0]])
    gt = np.array([[1.0, 1.0], [1.0, 1.0]])
    # errors: (1,1) and (0,0) -> mean = (1+1+0+0)/4 = 0.5
    assert metrics.action_mse(pred, gt) == 0.5


def test_action_mse_shape_mismatch():
    try:
        metrics.action_mse(np.zeros((2, 2)), np.zeros((3, 2)))
    except ValueError:
        return
    raise AssertionError("expected ValueError on shape mismatch")


def test_action_nll_formula():
    pred = np.zeros((1, 1))
    gt = np.zeros((1, 1))
    expect = 0.5 * math.log(2 * math.pi * 1.0)
    assert abs(metrics.action_nll(pred, gt, sigma=1.0) - expect) < 1e-9


def test_latency_stats_monotonic():
    stats = metrics.latency_stats([1, 2, 3, 4, 5])
    assert stats["mean"] == 3.0
    assert stats["min"] == 1.0 and stats["max"] == 5.0
    assert stats["p50"] <= stats["p95"]


def test_latency_stats_empty():
    stats = metrics.latency_stats([])
    assert all(math.isnan(v) for v in stats.values())
