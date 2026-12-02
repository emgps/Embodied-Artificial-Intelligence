"""On-disk data formats and conversion.

Supported (state/action streams; video streams are explicitly out of scope):

==========  ==========================  =====================
name        extension / layout          required deps
==========  ==========================  =====================
npz         ``*.npz``                   numpy
jsonl       ``*.jsonl``                 stdlib
hdf5        ``*.h5`` / ``*.hdf5``       h5py
parquet     ``*.parquet``               pyarrow / pandas
lerobot     a LeRobot-v2-style folder   pyarrow / pandas
==========  ==========================  =====================

Usage::

    from embodiedkit import EpisodeDataset
    from embodiedkit.formats import convert, available_formats

    ds = EpisodeDataset.load("data.h5")
    ds.save("data", fmt="lerobot")           # -> a LeRobot v2 directory
    convert("episode.npz", "out.jsonl")      # format auto-detected by extension

The canonical schema (see :mod:`embodiedkit.dataset`) is intentionally simple so
that every format maps onto it without loss (for proprioceptive data).
"""
from __future__ import annotations

import collections
import json
from pathlib import Path
from typing import Any

import numpy as np

from .dataset import Episode, EpisodeDataset

__all__ = ["save", "load", "convert", "detect_format", "available_formats"]


# --------------------------------------------------------------------------- #
# format detection & capability probing
# --------------------------------------------------------------------------- #
_EXT_TO_FORMAT = {
    ".npz": "npz",
    ".jsonl": "jsonl",
    ".ndjson": "jsonl",
    ".h5": "hdf5",
    ".hdf5": "hdf5",
    ".parquet": "parquet",
}


def _has(module: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(module) is not None


def available_formats() -> dict[str, bool]:
    """Map format name -> whether its optional dependencies are importable."""
    return {
        "npz": True,
        "jsonl": True,
        "hdf5": _has("h5py"),
        "parquet": _has("pyarrow") and _has("pandas"),
        "lerobot": _has("pyarrow") and _has("pandas"),
    }


def detect_format(path: str | Path) -> str:
    p = Path(path)
    if p.is_dir():
        if (p / "meta" / "info.json").exists():
            return "lerobot"
        raise ValueError(f"cannot detect format for directory {p} (no meta/info.json)")
    fmt = _EXT_TO_FORMAT.get(p.suffix.lower())
    if fmt is None:
        raise ValueError(f"cannot detect format for {p} (unknown extension {p.suffix!r})")
    return fmt


# --------------------------------------------------------------------------- #
# public API
# --------------------------------------------------------------------------- #
def save(dataset: EpisodeDataset, path: str | Path, fmt: str | None = None) -> None:
    fmt = fmt or detect_format(path)
    if fmt not in _WRITERS:
        raise ValueError(f"unsupported format {fmt!r}; available: {sorted(_WRITERS)}")
    _WRITERS[fmt](dataset, Path(path))


def load(path: str | Path, fmt: str | None = None) -> EpisodeDataset:
    fmt = fmt or detect_format(path)
    if fmt not in _READERS:
        raise ValueError(f"unsupported format {fmt!r}; available: {sorted(_READERS)}")
    return _READERS[fmt](Path(path))


def convert(
    src: str | Path,
    dst: str | Path,
    src_fmt: str | None = None,
    dst_fmt: str | None = None,
) -> EpisodeDataset:
    """Read ``src`` in any format and write it to ``dst`` in another."""
    ds = load(src, fmt=src_fmt)
    save(ds, dst, fmt=dst_fmt)
    return ds


# --------------------------------------------------------------------------- #
# shared helpers
# --------------------------------------------------------------------------- #
def _with_shapes(dataset: EpisodeDataset) -> dict[str, Any]:
    """Schema metadata needed to reconstruct arrays exactly after flattening."""
    if not dataset.episodes:
        return {"obs_keys": [], "obs_shapes": {}, "action_dim": 0, "dtypes": {}}
    ref = dataset.episodes[0]
    return {
        "obs_keys": dataset.observation_keys,
        "obs_shapes": {k: list(ref.observations[k].shape[1:]) for k in dataset.observation_keys},
        "action_dim": dataset.action_dim,
        "dtypes": {
            **{f"observation.{k}": str(ref.observations[k].dtype) for k in dataset.observation_keys},
            "action": str(ref.actions.dtype),
        },
    }


def _rows_and_meta(dataset: EpisodeDataset, tasks: list[str]) -> tuple[list[dict], dict]:
    meta = _with_shapes(dataset)
    obs_keys = meta["obs_keys"]
    rows: list[dict] = []
    index = 0
    for ei, e in enumerate(dataset.episodes):
        task_index = tasks.index(e.task) if e.task in tasks else 0
        for t in range(len(e)):
            row: dict[str, Any] = {
                "episode_index": ei,
                "frame_index": t,
                "index": index,
                "task_index": task_index,
                "timestamp": t / (e.fps or 10.0),
                "action": np.asarray(e.actions[t]).reshape(-1).tolist(),
            }
            for k in obs_keys:
                row[f"observation.{k}"] = np.asarray(e.observations[k][t]).reshape(-1).tolist()
            rows.append(row)
            index += 1
    return rows, meta


def _episodes_from_rows(rows: list[dict], meta: dict, tasks: list[str], fps: float) -> EpisodeDataset:
    obs_keys = meta["obs_keys"]
    obs_shapes = meta.get("obs_shapes", {})

    grouped: dict[int, list[dict]] = collections.defaultdict(list)
    for r in rows:
        grouped[int(r["episode_index"])].append(r)

    episodes: list[Episode] = []
    for ei in sorted(grouped):
        frames = sorted(grouped[ei], key=lambda r: int(r["frame_index"]))
        actions = np.array([f["action"] for f in frames], dtype=np.float32)
        observations: dict[str, np.ndarray] = {}
        for k in obs_keys:
            arr = np.array([f[f"observation.{k}"] for f in frames], dtype=np.float32)
            shape = obs_shapes.get(k, [])
            observations[k] = arr.reshape((len(frames), *shape)) if shape else arr
        task = tasks[int(frames[0].get("task_index", 0))] if tasks else ""
        episodes.append(Episode(observations=observations, actions=actions, task=task, fps=fps))
    return EpisodeDataset(episodes)


# --------------------------------------------------------------------------- #
# npz
# --------------------------------------------------------------------------- #
def _save_npz(ds: EpisodeDataset, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = ds.observation_keys
    arrays: dict[str, np.ndarray] = {
        "num_episodes": np.array([len(ds)]),
        "obs_keys": np.array(keys, dtype=object),
        "fps": np.array([ds.episodes[0].fps if ds.episodes else 10.0]),
        "tasks_json": np.array(json.dumps([e.task for e in ds.episodes])),
    }
    for i, e in enumerate(ds.episodes):
        arrays[f"ep{i}_actions"] = e.actions
        for k in keys:
            arrays[f"ep{i}_obs_{k}"] = e.observations[k]
    np.savez_compressed(path, **arrays)


def _load_npz(path: Path) -> EpisodeDataset:
    f = np.load(path, allow_pickle=True)
    n = int(f["num_episodes"][0])
    keys = [str(k) for k in f["obs_keys"]]
    fps = float(f["fps"][0]) if "fps" in f else 10.0
    tasks = json.loads(str(f["tasks_json"])) if "tasks_json" in f else [""] * n
    episodes = [
        Episode(
            observations={k: f[f"ep{i}_obs_{k}"] for k in keys},
            actions=f[f"ep{i}_actions"],
            task=tasks[i] if i < len(tasks) else "",
            fps=fps,
        )
        for i in range(n)
    ]
    return EpisodeDataset(episodes)


# --------------------------------------------------------------------------- #
# jsonl
# --------------------------------------------------------------------------- #
def _save_jsonl(ds: EpisodeDataset, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for e in ds.episodes:
            record = {
                "task": e.task,
                "fps": e.fps,
                "observations": {k: v.tolist() for k, v in e.observations.items()},
                "actions": e.actions.tolist(),
            }
            f.write(json.dumps(record) + "\n")


def _load_jsonl(path: Path) -> EpisodeDataset:
    episodes: list[Episode] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            episodes.append(
                Episode(
                    observations={k: np.array(v) for k, v in rec["observations"].items()},
                    actions=np.array(rec["actions"]),
                    task=rec.get("task", ""),
                    fps=rec.get("fps", 10.0),
                )
            )
    return EpisodeDataset(episodes)


# --------------------------------------------------------------------------- #
# hdf5
# --------------------------------------------------------------------------- #
def _require(module: str, extra: str) -> Any:
    import importlib

    try:
        return importlib.import_module(module)
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(f"format requires `{module}`. Install with: pip install {extra}") from exc


def _save_hdf5(ds: EpisodeDataset, path: Path) -> None:
    h5py = _require("h5py", "h5py")
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.attrs["num_episodes"] = len(ds)
        f.attrs["obs_keys_json"] = json.dumps(ds.observation_keys)
        for i, e in enumerate(ds.episodes):
            g = f.create_group(f"ep{i}")
            g.attrs["task"] = e.task
            g.attrs["fps"] = e.fps
            og = g.create_group("observations")
            for k, v in e.observations.items():
                og.create_dataset(k, data=v)
            g.create_dataset("actions", data=e.actions)


def _load_hdf5(path: Path) -> EpisodeDataset:
    h5py = _require("h5py", "h5py")
    episodes: list[Episode] = []
    with h5py.File(path, "r") as f:
        n = int(f.attrs["num_episodes"])
        keys = json.loads(f.attrs["obs_keys_json"])
        for i in range(n):
            g = f[f"ep{i}"]
            observations = {k: np.array(g["observations"][k]) for k in keys}
            episodes.append(
                Episode(
                    observations=observations,
                    actions=np.array(g["actions"]),
                    task=str(g.attrs["task"]),
                    fps=float(g.attrs["fps"]),
                )
            )
    return EpisodeDataset(episodes)


# --------------------------------------------------------------------------- #
# parquet (flat, multi-episode) + LeRobot v2 directory
# --------------------------------------------------------------------------- #
def _write_parquet_rows(rows: list[dict], meta: dict, path: Path) -> None:
    pd = _require("pandas", "pandas pyarrow")
    pa = _require("pyarrow", "pandas pyarrow")
    import pyarrow.parquet as pq

    df = pd.DataFrame(rows)
    table = pa.Table.from_pandas(df, preserve_index=False)
    schema_meta = dict(table.schema.metadata or {})
    schema_meta[b"embodiedkit"] = json.dumps(meta).encode("utf-8")
    table = table.replace_schema_metadata(schema_meta)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


def _read_parquet_rows(path: Path) -> tuple[list[dict], dict]:
    _require("pyarrow", "pandas pyarrow")
    import pyarrow.parquet as pq

    table = pq.read_table(path)
    md = table.schema.metadata or {}
    meta = json.loads(md[b"embodiedkit"]) if b"embodiedkit" in md else {}
    rows = table.to_pylist()
    return rows, meta


def _save_parquet(ds: EpisodeDataset, path: Path) -> None:
    tasks = ds.tasks or [""]
    rows, meta = _rows_and_meta(ds, tasks)
    meta["tasks"] = tasks
    meta["fps"] = ds.episodes[0].fps if ds.episodes else 10.0
    _write_parquet_rows(rows, meta, path)


def _load_parquet(path: Path) -> EpisodeDataset:
    rows, meta = _read_parquet_rows(path)
    tasks = meta.get("tasks", [""])
    fps = meta.get("fps", 10.0)
    return _episodes_from_rows(rows, meta, tasks, fps)


def _save_lerobot(ds: EpisodeDataset, root: Path) -> None:
    _require("pyarrow", "pandas pyarrow")
    pd = _require("pandas", "pandas pyarrow")
    import pyarrow as pa
    import pyarrow.parquet as pq

    tasks = ds.tasks or [""]
    root.mkdir(parents=True, exist_ok=True)
    (root / "meta").mkdir(exist_ok=True)
    (root / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)

    meta = _with_shapes(ds)
    fps = ds.episodes[0].fps if ds.episodes else 10.0

    features: dict[str, Any] = {}
    for k in meta["obs_keys"]:
        features[f"observation.{k}"] = {"dtype": "float32", "shape": meta["obs_shapes"].get(k, []), "names": None}
    features["action"] = {"dtype": "float32", "shape": [meta["action_dim"]], "names": None}
    for name, dtype in (("timestamp", "float32"), ("frame_index", "int64"), ("episode_index", "int64"), ("index", "int64"), ("task_index", "int64")):
        features[name] = {"dtype": dtype, "shape": [1], "names": None}

    info = {
        "codebase_version": "v2.0",
        "robot_type": ds.meta.get("robot_type", "unknown"),
        "total_episodes": len(ds),
        "total_frames": ds.num_transitions,
        "total_tasks": len(tasks),
        "fps": fps,
        "splits": {"train": f"0:{len(ds)}"},
        "data_path": "data/chunk-{chunk_index:03d}/episode_{episode_index:06d}.parquet",
        "video_path": None,
        "chunks_size": 1000,
        "features": features,
    }
    (root / "meta" / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    with (root / "meta" / "episodes.jsonl").open("w", encoding="utf-8") as f:
        for i, e in enumerate(ds.episodes):
            f.write(json.dumps({"episode_index": i, "tasks": [e.task] if e.task else [], "length": len(e)}) + "\n")
    with (root / "meta" / "tasks.jsonl").open("w", encoding="utf-8") as f:
        for j, t in enumerate(tasks):
            f.write(json.dumps({"task_index": j, "task": t}) + "\n")

    global_index = 0
    for i, e in enumerate(ds.episodes):
        rows = []
        ti = tasks.index(e.task) if e.task in tasks else 0
        for t in range(len(e)):
            row: dict[str, Any] = {
                "action": np.asarray(e.actions[t]).reshape(-1).tolist(),
                "timestamp": t / (e.fps or 10.0),
                "frame_index": t,
                "episode_index": i,
                "index": global_index,
                "task_index": ti,
            }
            for k in meta["obs_keys"]:
                row[f"observation.{k}"] = np.asarray(e.observations[k][t]).reshape(-1).tolist()
            rows.append(row)
            global_index += 1
        table = pa.Table.from_pandas(pd.DataFrame(rows), preserve_index=False)
        pq.write_table(table, root / "data" / "chunk-000" / f"episode_{i:06d}.parquet")


def _load_lerobot(root: Path) -> EpisodeDataset:
    import pyarrow.parquet as pq

    info = json.loads((root / "meta" / "info.json").read_text(encoding="utf-8"))
    fps = float(info.get("fps", 10.0))
    tasks: list[str] = []
    tasks_file = root / "meta" / "tasks.jsonl"
    if tasks_file.exists():
        for line in tasks_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                tasks.append(json.loads(line)["task"])

    obs_keys: list[str] = []
    obs_shapes: dict[str, list] = {}
    for name, spec in info.get("features", {}).items():
        if name.startswith("observation."):
            key = name.split("observation.", 1)[1]
            if key == "images" or key.startswith("images."):
                continue
            obs_keys.append(key)
            obs_shapes[key] = list(spec.get("shape", []))

    data_dir = root / "data"
    all_rows: list[dict] = []
    for parquet in sorted(data_dir.rglob("*.parquet")):
        table = pq.read_table(parquet)
        all_rows.extend(table.to_pylist())

    meta = {"obs_keys": obs_keys, "obs_shapes": obs_shapes}
    return _episodes_from_rows(all_rows, meta, tasks, fps)


_WRITERS = {
    "npz": _save_npz,
    "jsonl": _save_jsonl,
    "hdf5": _save_hdf5,
    "parquet": _save_parquet,
    "lerobot": _save_lerobot,
}

_READERS = {
    "npz": _load_npz,
    "jsonl": _load_jsonl,
    "hdf5": _load_hdf5,
    "parquet": _load_parquet,
    "lerobot": _load_lerobot,
}
