"""End-to-end quickstart for embodiedkit.

Run with::

    python examples/quickstart.py

It exercises the two things the toolkit is for:

1. **Data**  - collect a dataset, validate it, and convert it across formats.
2. **Eval**  - score a policy offline (action error) and online (success +
   per-stage latency), then render a Markdown report.
"""
from __future__ import annotations

from pathlib import Path

from embodiedkit import (
    EpisodeDataset,
    ReachEnv,
    ScriptedReachPolicy,
    StagedPolicy,
    evaluate,
    evaluate_offline,
    render_markdown,
)
from embodiedkit import formats as fmt

OUT = Path(__file__).parent / "out"
OUT.mkdir(exist_ok=True)


def main() -> None:
    # 1) collect a dataset with a scripted "teacher" ---------------------------------
    dataset = EpisodeDataset.from_policy(ReachEnv(seed=0), ScriptedReachPolicy(), num_episodes=20)
    print(f"[data] {len(dataset)} episodes / {dataset.num_transitions} transitions")
    problems = dataset.validate()
    print(f"[data] validation: {'OK' if not problems else problems}")

    # 2) convert it across every format its deps allow -------------------------------
    print("\n[data] format conversion")
    for name, enabled in fmt.available_formats().items():
        if not enabled:
            print(f"  - {name:<8} skipped (deps not installed)")
            continue
        if name == "lerobot":
            path = OUT / "lerobot"
            dataset.save(path, fmt="lerobot")
        else:
            ext = {"npz": ".npz", "jsonl": ".jsonl", "hdf5": ".h5", "parquet": ".parquet"}[name]
            path = OUT / f"dataset{ext}"
            dataset.save(path)
        reloaded = EpisodeDataset.load(path)
        ok = len(reloaded) == len(dataset) and reloaded.num_transitions == dataset.num_transitions
        print(f"  - {name:<8} round-trip {'ok' if ok else 'FAILED'} ({path})")

    # 3) evaluate a policy offline + online, with latency profiling -------------------
    expert = ScriptedReachPolicy()
    offline = evaluate_offline(expert, dataset)

    staged = StagedPolicy(expert)
    online = evaluate(staged, ReachEnv(seed=0), num_episodes=30)

    report = render_markdown(online, offline=offline, title="embodiedkit quickstart")
    (OUT / "report.md").write_text(report, encoding="utf-8")
    print(f"\n[eval] success_rate={online.success_rate:.3f}  "
          f"action_mse={offline['action_mse']:.4f}  "
          f"latency_mean={online.latency['mean']:.2f}ms")
    print(f"[eval] report -> {OUT / 'report.md'}")


if __name__ == "__main__":
    main()
