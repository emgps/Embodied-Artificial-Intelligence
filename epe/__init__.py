"""EPE — Embodied Policy Evaluation toolkit.

一个轻量、零依赖（仅 NumPy）的具身智能策略评测与失败分析工具包。

设计目标：把一条机器人策略的评测链路从「离线指标 -> 仿真任务 -> 延迟剖析 ->
失败分析」统一到一个可复用、可扩展的框架里，方便接入 LIBERO / SimplerEnv /
LeRobot 等真实基准，也方便在 CPU 上做快速迭代。
"""
from .metrics import (
    action_mse,
    action_nll,
    latency_stats,
    success_rate,
)
from .policy import (
    Policy,
    RandomPolicy,
    ReplayPolicy,
    ScriptedReachPolicy,
    ZeroPolicy,
)
from .envs import ReachEnv
from .runner import EpisodeResult, EvalResult, evaluate, evaluate_offline
from .report import render_markdown

__version__ = "0.1.0"

__all__ = [
    "action_mse",
    "action_nll",
    "latency_stats",
    "success_rate",
    "Policy",
    "RandomPolicy",
    "ReplayPolicy",
    "ScriptedReachPolicy",
    "ZeroPolicy",
    "ReachEnv",
    "EpisodeResult",
    "EvalResult",
    "evaluate",
    "evaluate_offline",
    "render_markdown",
    "__version__",
]
