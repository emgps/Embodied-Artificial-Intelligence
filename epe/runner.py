"""评测主循环：在线（仿真 rollout）与离线（数据集）两种评测。"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .dataset import EpisodeDataset
from .metrics import action_mse, action_nll, latency_stats, success_rate
from .policy import Observation, Policy


@dataclass
class EpisodeResult:
    success: bool
    steps: int
    final_distance: float
    total_return: float
    latencies_ms: list[float] = field(default_factory=list)


@dataclass
class EvalResult:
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


def evaluate(
    policy: Policy,
    env,
    num_episodes: int = 50,
    warmup_steps: int = 5,
) -> EvalResult:
    """在仿真环境中评估策略，返回成功率、回报、步数与延迟统计。"""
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

        while not done:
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
            final_dist = step.info["distance"]
            success = bool(step.info["success"])

        episodes.append(EpisodeResult(success, steps, final_dist, total_return, latencies))

    stage_latency: dict[str, dict[str, float]] = {}
    if hasattr(policy, "stage_history") and policy.stage_history:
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
    """在离线数据集上评估策略，返回动作 MSE 与 NLL。"""
    obs, gt = dataset.flatten()
    preds = [
        policy.predict({"state": obs["state"][i], "goal": obs["goal"][i]})
        for i in range(len(gt))
    ]
    pred = np.stack(preds, axis=0)
    return {
        "action_mse": action_mse(pred, gt),
        "action_nll": action_nll(pred, gt, sigma=sigma),
        "num_transitions": float(len(gt)),
    }
