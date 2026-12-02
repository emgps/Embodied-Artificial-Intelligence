"""Evaluation runners.

Two complementary loops:

* :func:`evaluate` — online: roll a policy out in a ``reset``/``step`` environment
  and measure **task** metrics (success rate) plus **system** metrics (latency).
* :func:`evaluate_offline` — offline: score a policy against a recorded dataset
  with **learning** metrics (action MSE / NLL).

Both are environment- and policy-agnostic: anything that obeys the small
contracts in :mod:`embodiedkit.env` / :mod:`embodiedkit.policy` plugs in.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .dataset import EpisodeDataset
from .metrics import action_mse, action_nll, latency_stats, success_rate
from .policy import Observation, Policy

__all__ = ["EpisodeResult", "EvalResult", "evaluate", "evaluate_offline"]


@dataclass
class EpisodeResult:
    """Outcome of one episode."""

    success: bool
    steps: int
    final_distance: float
    total_return: float
    latencies_ms: list[float] = field(default_factory=list)


@dataclass
class EvalResult:
    """Aggregated result of an online evaluation."""

    policy_name: str
    env_name: str
    num_episodes: int
    success_rate: float
    avg_return: float
    avg_steps: float
    latency: dict[str, float]
    stage_latency: dict[str, dict[str, float]] = field(default_factory=dict)
    episodes: list[EpisodeResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy": self.policy_name,
            "env": self.env_name,
            "num_episodes": self.num_episodes,
            "success_rate": self.success_rate,
            "avg_return": self.avg_return,
            "avg_steps": self.avg_steps,
            "latency_ms": self.latency,
            "stage_latency_ms": self.stage_latency,
        }


def _read_success(info: dict) -> bool:
    """Best-effort success flag, compatible with common benchmark conventions."""
    for key in ("success", "is_success", "task_success"):
        if key in info:
            return bool(info[key])
    return False


def evaluate(
    policy: Policy,
    env,
    num_episodes: int = 50,
    warmup_steps: int = 5,
    max_steps: int = 1000,
) -> EvalResult:
    """Roll ``policy`` out in ``env`` and aggregate task / system metrics.

    Args:
        policy: any object with ``predict(obs) -> action`` (see :class:`Policy`).
        env: any object with ``reset() -> obs`` and ``step(action) -> StepResult``.
        num_episodes: number of episodes to run.
        warmup_steps: steps excluded from latency stats to remove first-call
            overhead (allocations, CUDA/cuDNN warm-up, mmap faults, ...).
        max_steps: hard safety cap per episode to guard against non-terminating
            environments.
    """
    episodes: list[EpisodeResult] = []
    all_latencies: list[float] = []
    warmup_left = warmup_steps

    for _ in range(num_episodes):
        obs: Observation = env.reset()
        if hasattr(policy, "reset"):
            policy.reset()
        total_return, done, steps = 0.0, False, 0
        latencies: list[float] = []
        final_dist = float("nan")
        success = False

        while not done and steps < max_steps:
            t0 = time.perf_counter()
            action = policy.predict(obs)
            dt_ms = (time.perf_counter() - t0) * 1e3

            if warmup_left > 0:
                warmup_left -= 1
            else:
                latencies.append(dt_ms)
                all_latencies.append(dt_ms)

            step = env.step(action)
            obs, done = step.obs, step.done
            total_return += step.reward
            steps += 1
            info = step.info or {}
            if "distance" in info:
                final_dist = float(info["distance"])
            success = _read_success(info)

        episodes.append(EpisodeResult(success, steps, final_dist, total_return, latencies))

    stage_latency: dict[str, dict[str, float]] = {}
    if getattr(policy, "stage_history", None):
        stage_latency = {k: latency_stats(v) for k, v in policy.stage_history.items()}

    return EvalResult(
        policy_name=type(policy).__name__,
        env_name=type(env).__name__,
        num_episodes=num_episodes,
        success_rate=success_rate([e.success for e in episodes]),
        avg_return=float(np.mean([e.total_return for e in episodes])),
        avg_steps=float(np.mean([e.steps for e in episodes])),
        latency=latency_stats(all_latencies),
        stage_latency=stage_latency,
        episodes=episodes,
    )


def evaluate_offline(
    policy: Policy,
    dataset: EpisodeDataset,
    sigma: float = 1.0,
) -> dict[str, float]:
    """Score ``policy`` against a recorded dataset (action MSE / NLL).

    Each transition is treated independently: the policy is asked to predict the
    recorded action from the recorded observation. This mirrors the standard
    "offline error" column in VLA papers.
    """
    obs, gt = dataset.flatten()
    n = len(gt)
    preds = [np.asarray(policy.predict({k: obs[k][i] for k in obs}), dtype=np.float64) for i in range(n)]
    pred = np.stack(preds, axis=0)
    return {
        "action_mse": action_mse(pred, gt),
        "action_nll": action_nll(pred, gt, sigma=sigma),
        "num_transitions": float(n),
    }
