from __future__ import annotations

import numpy as np
import pytest

from embodiedkit import EpisodeDataset, ReachEnv, formats
from embodiedkit.policy import ScriptedReachPolicy


def _dataset(seed: int = 0, n: int = 3) -> EpisodeDataset:
    return EpisodeDataset.from_policy(ReachEnv(seed=seed), ScriptedReachPolicy(), num_episodes=n)


def _assert_same(a: EpisodeDataset, b: EpisodeDataset) -> None:
    assert len(a) == len(b)
    obs_a, act_a = a.flatten()
    obs_b, act_b = b.flatten()
    assert set(obs_a) == set(obs_b)
    for k in obs_a:
        assert np.allclose(obs_a[k], obs_b[k]), f"observation {k!r} differs"
    assert np.allclose(act_a, act_b), "actions differ"


@pytest.mark.parametrize("fmt,ext", [("npz", ".npz"), ("jsonl", ".jsonl"), ("hdf5", ".h5"), ("parquet", ".parquet")])
def test_roundtrip_file_formats(tmp_path, fmt, ext):
    if fmt == "hdf5":
        pytest.importorskip("h5py")
    if fmt == "parquet":
        pytest.importorskip("pyarrow")
        pytest.importorskip("pandas")
    ds = _dataset(seed=1)
    path = tmp_path / f"data{ext}"
    ds.save(path)
    assert formats.detect_format(path) == fmt
    _assert_same(ds, EpisodeDataset.load(path))


def test_roundtrip_lerobot(tmp_path):
    pytest.importorskip("pyarrow")
    pytest.importorskip("pandas")
    ds = _dataset(seed=2)
    root = tmp_path / "lerobot"
    ds.save(root, fmt="lerobot")
    assert (root / "meta" / "info.json").exists()
    assert (root / "meta" / "episodes.jsonl").exists()
    assert (root / "data" / "chunk-000" / "episode_000000.parquet").exists()
    assert formats.detect_format(root) == "lerobot"
    _assert_same(ds, EpisodeDataset.load(root))


def test_convert_between_formats(tmp_path):
    pytest.importorskip("pyarrow")
    pytest.importorskip("pandas")
    ds = _dataset(seed=3)
    src = tmp_path / "data.jsonl"
    dst = tmp_path / "data.parquet"
    ds.save(src)
    formats.convert(src, dst)
    _assert_same(ds, EpisodeDataset.load(dst))


def test_detect_format_errors(tmp_path):
    with pytest.raises(ValueError):
        formats.detect_format(tmp_path / "nope.xyz")
    with pytest.raises(ValueError):
        formats.detect_format(tmp_path)  # directory without meta/info.json


def test_available_formats():
    avail = formats.available_formats()
    assert avail["npz"] and avail["jsonl"]
    assert set(avail) == {"npz", "jsonl", "hdf5", "parquet", "lerobot"}


def test_unknown_format_raises(tmp_path):
    ds = _dataset(seed=0, n=1)
    with pytest.raises(ValueError):
        formats.save(ds, tmp_path / "x.bin", fmt="bogus")
    with pytest.raises(ValueError):
        formats.load(tmp_path / "x.bin", fmt="bogus")
