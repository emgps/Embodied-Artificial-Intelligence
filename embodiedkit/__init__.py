"""embodiedkit - a lightweight, CPU-first toolkit for embodied AI.

Two problems, one small library:

1. **Data** — robot datasets live in a zoo of formats (HDF5, JSONL, Parquet,
   LeRobot v2, ...). ``embodiedkit.formats`` normalises them all into one
   canonical schema and converts between them::

       embodiedkit convert data.h5 data.parquet

2. **Evaluation** — scoring a policy is more than one number. ``embodiedkit``
   measures the three layers that matter (offline action error, simulated task
   success, and per-stage latency) and renders a failure-analysis report::

       embodiedkit demo --policy scripted --out report.md

Everything runs on CPU with only NumPy required; HDF5 / Parquet / LeRobot
support light up when the optional deps are installed.
"""
from __future__ import annotations

from .env import ENVS, ReachEnv, StepResult
from .registry import Registry
from .dataset import Episode, EpisodeDataset
from .metrics import action_mse, action_nll, latency_stats, success_rate
from .models import HuggingFaceVLA, MockVLA, VLA
from .policy import (
    POLICIES,
    CallablePolicy,
    Policy,
    RandomPolicy,
    ReplayPolicy,
    ScriptedReachPolicy,
    ZeroPolicy,
)
from .profiling import StagedPolicy
from .report import render_markdown
from .runner import EpisodeResult, EvalResult, evaluate, evaluate_offline

__version__ = "0.2.0"

__all__ = [
    "__version__",
    # registry
    "Registry", "POLICIES", "ENVS",
    # policy
    "Policy", "ZeroPolicy", "RandomPolicy", "ScriptedReachPolicy", "ReplayPolicy", "CallablePolicy",
    # env
    "ReachEnv", "StepResult",
    # data
    "Episode", "EpisodeDataset",
    # metrics
    "success_rate", "action_mse", "action_nll", "latency_stats",
    # profiling / eval / report
    "StagedPolicy", "evaluate", "evaluate_offline", "EvalResult", "EpisodeResult", "render_markdown",
    # models
    "VLA", "MockVLA", "HuggingFaceVLA",
    # subpackage
    "formats",
]

from . import formats  # noqa: E402  (import last to avoid cycles)
