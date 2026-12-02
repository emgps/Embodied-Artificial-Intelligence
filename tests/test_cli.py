from __future__ import annotations

import numpy as np

from embodiedkit import EpisodeDataset, ReachEnv, formats
from embodiedkit.cli import main
from embodiedkit.policy import ScriptedReachPolicy


def test_cli_formats(capsys):
    main(["formats"])
    out = capsys.readouterr().out
    assert "npz" in out and "lerobot" in out


def test_cli_online_writes_report(tmp_path, capsys):
    out = tmp_path / "online.md"
    main(["online", "--policy", "scripted", "--episodes", "5", "--out", str(out)])
    assert out.exists()
    assert "success_rate" in out.read_text(encoding="utf-8")
    assert "Online Evaluation" in capsys.readouterr().out


def test_cli_demo_and_convert(tmp_path):
    report = tmp_path / "report.md"
    main(["demo", "--policy", "mock", "--collect", "4", "--episodes", "4", "--out", str(report)])
    assert report.exists()

    # build a source dataset and convert it end to end through the CLI
    ds = EpisodeDataset.from_policy(ReachEnv(seed=0), ScriptedReachPolicy(), num_episodes=3)
    src = tmp_path / "data.jsonl"
    dst = tmp_path / "data.parquet"
    ds.save(src)

    import pytest

    pytest.importorskip("pyarrow")
    pytest.importorskip("pandas")
    main(["convert", str(src), str(dst)])
    loaded = formats.load(dst)
    assert len(loaded) == 3
    assert np.allclose(loaded.flatten()[1], ds.flatten()[1])


def test_cli_inspect(tmp_path, capsys):
    ds = EpisodeDataset.from_policy(ReachEnv(seed=0), ScriptedReachPolicy(), num_episodes=2)
    path = tmp_path / "data.h5"
    import pytest

    pytest.importorskip("h5py")
    ds.save(path)
    main(["inspect", str(path)])
    out = capsys.readouterr().out
    assert "num_episodes" in out
    assert "valid: True" in out
