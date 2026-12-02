"""Canonical in-memory schema for robot / embodied datasets.

Everything in the data layer is normalised to :class:`Episode` /
:class:`EpisodeDataset`, then serialised to any supported on-disk format by
:mod:`embodiedkit.formats`. This is the "lingua franca" that lets you move data
between HDF5, JSONL, Parquet, LeRobot v2, etc.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Episode:
    """A single trajectory.

    observations: mapping name -> array of shape (T, ...). Common keys follow the
        LeRobot convention, e.g. ``state``, ``image``.
    actions: array of shape (T, action_dim).
    """

    observations: dict[str, np.ndarray]
    actions: np.ndarray
    task: str = ""
    fps: float = 10.0

    def __post_init__(self) -> None:
        self.actions = np.asarray(self.actions, dtype=np.float32)
        self.observations = {k: np.asarray(v) for k, v in self.observations.items()}

    def __len__(self) -> int:
        return int(self.actions.shape[0])

    @property
    def length(self) -> int:
        return len(self)

    @property
    def action_dim(self) -> int:
        return int(self.actions.shape[1]) if self.actions.ndim == 2 else 0

    def validate(self) -> list[str]:
        problems: list[str] = []
        t = len(self.actions)
        if self.actions.ndim != 2:
            problems.append(f"actions must be 2-D, got shape {self.actions.shape}")
        for name, arr in self.observations.items():
            if len(arr) != t:
                problems.append(f"observation {name!r} length {len(arr)} != actions length {t}")
        if not np.all(np.isfinite(self.actions)):
            problems.append("actions contain NaN/Inf")
        for name, arr in self.observations.items():
            if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
                problems.append(f"observation {name!r} contains NaN/Inf")
        return problems


@dataclass
class EpisodeDataset:
    episodes: list[Episode] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    # ---- basic access -------------------------------------------------
    def __len__(self) -> int:
        return len(self.episodes)

    def __getitem__(self, index: int) -> Episode:
        return self.episodes[index]

    def __iter__(self):
        return iter(self.episodes)

    @property
    def num_transitions(self) -> int:
        return int(sum(len(e) for e in self.episodes))

    @property
    def observation_keys(self) -> list[str]:
        keys: set[str] = set()
        for e in self.episodes:
            keys.update(e.observations)
        return sorted(keys)

    @property
    def action_dim(self) -> int:
        return self.episodes[0].action_dim if self.episodes else 0

    @property
    def tasks(self) -> list[str]:
        seen: list[str] = []
        for e in self.episodes:
            if e.task and e.task not in seen:
                seen.append(e.task)
        return seen

    # ---- conversion helpers ------------------------------------------
    def flatten(self) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Stack all episodes into (observations, actions) arrays."""
        if not self.episodes:
            raise ValueError("empty dataset")
        keys = self.observation_keys
        obs = {k: np.concatenate([e.observations[k] for e in self.episodes], axis=0) for k in keys}
        actions = np.concatenate([e.actions for e in self.episodes], axis=0)
        return obs, actions

    def validate(self) -> list[str]:
        """Return a list of problems (empty == healthy). A data quality gate."""
        problems: list[str] = []
        if not self.episodes:
            problems.append("dataset has no episodes")
        keys_reference: set[str] | None = None
        for i, e in enumerate(self.episodes):
            for p in e.validate():
                problems.append(f"episode {i}: {p}")
            ks = set(e.observations)
            if keys_reference is None:
                keys_reference = ks
            elif ks != keys_reference:
                missing = keys_reference - ks
                extra = ks - keys_reference
                problems.append(f"episode {i}: observation keys differ (missing={sorted(missing)}, extra={sorted(extra)})")
        return problems

    def stats(self) -> dict:
        """Summary statistics used for data-quality reports."""
        if not self.episodes:
            return {"num_episodes": 0}
        lengths = np.array([len(e) for e in self.episodes])
        _, actions = self.flatten()
        by_key: dict[str, dict[str, float]] = {}
        for k in self.observation_keys:
            arr = np.concatenate([e.observations[k] for e in self.episodes], axis=0)
            arr = arr.astype(np.float64).reshape(len(arr), -1)
            by_key[k] = {
                "shape": list(self.episodes[0].observations[k].shape[1:]),
                "mean": float(arr.mean()),
                "std": float(arr.std()),
                "min": float(arr.min()),
                "max": float(arr.max()),
            }
        return {
            "num_episodes": len(self.episodes),
            "num_transitions": self.num_transitions,
            "action_dim": self.action_dim,
            "episode_len_mean": float(lengths.mean()),
            "episode_len_min": int(lengths.min()),
            "episode_len_max": int(lengths.max()),
            "action_mean": float(actions.astype(np.float64).mean()),
            "action_std": float(actions.astype(np.float64).std()),
            "tasks": self.tasks,
            "observation_stats": by_key,
        }

    # ---- persistence (delegates to formats) ---------------------------
    def save(self, path: str | Path, fmt: str | None = None) -> None:
        from . import formats

        formats.save(self, path, fmt=fmt)

    @classmethod
    def load(cls, path: str | Path, fmt: str | None = None) -> "EpisodeDataset":
        from . import formats

        return formats.load(path, fmt=fmt)

    # ---- collection ---------------------------------------------------
    @classmethod
    def from_policy(cls, env, policy, num_episodes: int) -> "EpisodeDataset":
        """Roll out ``policy`` in ``env`` to collect a dataset (a "teacher" loop)."""
        episodes: list[Episode] = []
        for _ in range(num_episodes):
            obs = env.reset()
            if hasattr(policy, "reset"):
                policy.reset()
            collected: dict[str, list] = {}
            actions: list = []
            done = False
            while not done:
                action = np.asarray(policy.predict(obs), dtype=np.float32)
                for k, v in obs.items():
                    collected.setdefault(k, []).append(np.asarray(v))
                actions.append(action)
                step = env.step(action)
                obs, done = step.obs, step.done
            episodes.append(
                Episode(
                    observations={k: np.stack(v, axis=0) for k, v in collected.items()},
                    actions=np.stack(actions, axis=0),
                )
            )
        return cls(episodes)
