"""Command line interface: ``python -m embodiedkit <command> ...``.

Commands:
    online    evaluate a policy in a simulated environment
    offline   evaluate a policy against a recorded dataset
    demo      collect -> offline + online evaluation -> Markdown report
    convert   convert a dataset between on-disk formats
    inspect   print dataset statistics / run the validation gate
    formats   list supported formats and whether their deps are installed
"""
from __future__ import annotations

import argparse
import inspect
from pathlib import Path

from . import formats as fmt
from .dataset import EpisodeDataset
from .env import ReachEnv
from .policy import POLICIES, Policy
from .profiling import StagedPolicy
from .report import render_markdown
from .runner import evaluate, evaluate_offline


def _make_policy(name: str, seed: int, action_dim: int = 2) -> Policy:
    if name == "staged":
        # latency-profiling wrapper around the expert policy: high success *and*
        # a per-stage breakdown, so the demo showcases the whole report.
        return StagedPolicy(POLICIES.get("scripted")())
    cls = POLICIES.get(name)
    kwargs: dict = {"action_dim": action_dim}
    if "seed" in inspect.signature(cls.__init__).parameters:
        kwargs["seed"] = seed
    return cls(**kwargs)


def cmd_online(args: argparse.Namespace) -> None:
    env = ReachEnv(seed=args.seed)
    policy = _make_policy(args.policy, args.seed, env.action_dim)
    result = evaluate(policy, env, num_episodes=args.episodes)
    report = render_markdown(result, title=f"Online Evaluation - {args.policy}")
    print(report)
    if args.out:
        Path(args.out).write_text(report, encoding="utf-8")
        print(f"\n[saved] {args.out}")


def cmd_offline(args: argparse.Namespace) -> None:
    env = ReachEnv(seed=args.seed)
    dataset = EpisodeDataset.from_policy(env, POLICIES.get("scripted")(), num_episodes=args.collect)
    problems = dataset.validate()
    print(f"dataset: {len(dataset)} episodes, {dataset.num_transitions} transitions, valid={not problems}")
    for p in problems:
        print("  !", p)

    policy = _make_policy(args.policy, args.seed, env.action_dim)
    metrics = evaluate_offline(policy, dataset)
    print("\n## Offline metrics")
    for k, v in metrics.items():
        print(f"- {k}: {v:.4f}")

    if args.out:
        online = evaluate(_make_policy(args.policy, args.seed, env.action_dim), ReachEnv(seed=args.seed), num_episodes=args.episodes)
        report = render_markdown(online, offline=metrics, title=f"Offline + Online - {args.policy}")
        Path(args.out).write_text(report, encoding="utf-8")
        print(f"\n[saved] {args.out}")


def cmd_demo(args: argparse.Namespace) -> None:
    """Full pipeline: collect -> offline eval -> online eval -> report (+ format export)."""
    env = ReachEnv(seed=args.seed)
    dataset = EpisodeDataset.from_policy(env, POLICIES.get("scripted")(), num_episodes=args.collect)
    print(f"[demo] collected {len(dataset)} episodes / {dataset.num_transitions} transitions")
    print(f"[demo] validation: {'OK' if not dataset.validate() else dataset.validate()}")

    policy = _make_policy(args.policy, args.seed, env.action_dim)
    offline = evaluate_offline(policy, dataset)
    online = evaluate(_make_policy(args.policy, args.seed, env.action_dim), ReachEnv(seed=args.seed), num_episodes=args.episodes)
    report = render_markdown(online, offline=offline, title="embodiedkit demo report")

    out = Path(args.out or "report.md")
    out.write_text(report, encoding="utf-8")
    print(f"[demo] report -> {out}")

    if args.export_dir:
        root = Path(args.export_dir)
        root.mkdir(parents=True, exist_ok=True)
        for name, enabled in fmt.available_formats().items():
            if not enabled:
                print(f"[demo] skip {name} (deps missing)")
                continue
            if name == "lerobot":
                dataset.save(root / name, fmt="lerobot")
            else:
                ext = {"npz": ".npz", "jsonl": ".jsonl", "hdf5": ".h5", "parquet": ".parquet"}[name]
                dataset.save(root / f"dataset{ext}")
        print(f"[demo] exported datasets -> {root}")


def cmd_convert(args: argparse.Namespace) -> None:
    src_fmt = args.src_format or fmt.detect_format(args.src)
    dst_fmt = args.dst_format or fmt.detect_format(args.dst)
    ds = fmt.convert(args.src, args.dst, src_fmt=src_fmt, dst_fmt=dst_fmt)
    print(f"converted {src_fmt} -> {dst_fmt}: {len(ds)} episodes, {ds.num_transitions} transitions")
    print(f"  {args.src} -> {args.dst}")
    problems = ds.validate()
    if problems:
        print("  validation warnings:")
        for p in problems:
            print("   !", p)


def cmd_inspect(args: argparse.Namespace) -> None:
    ds = EpisodeDataset.load(args.path, fmt=args.format)
    import json

    print(json.dumps(ds.stats(), indent=2, ensure_ascii=False))
    problems = ds.validate()
    print(f"\nvalid: {not problems}")
    for p in problems:
        print("  !", p)


def cmd_formats(_: argparse.Namespace) -> None:
    print("format      available  extensions")
    print("--------    ---------  ----------")
    ext = {"npz": ".npz", "jsonl": ".jsonl/.ndjson", "hdf5": ".h5/.hdf5", "parquet": ".parquet", "lerobot": "directory"}
    for name, ok in fmt.available_formats().items():
        print(f"{name:<10}  {'yes' if ok else 'no':<9}  {ext[name]}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="embodiedkit", description="A CPU-first evaluation & data toolkit for embodied AI")
    parser.add_argument("--seed", type=int, default=0)
    sub = parser.add_subparsers(dest="command", required=True)

    choices = [p for p in POLICIES.list() if p != "callable"] + ["staged"]

    p = sub.add_parser("online", help="evaluate a policy in a simulated environment")
    p.add_argument("--policy", default="scripted", choices=choices)
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_online)

    p = sub.add_parser("offline", help="evaluate a policy against a recorded dataset")
    p.add_argument("--policy", default="random", choices=choices)
    p.add_argument("--collect", type=int, default=20)
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_offline)

    p = sub.add_parser("demo", help="collect -> evaluate -> Markdown report")
    p.add_argument("--policy", default="staged", choices=choices)
    p.add_argument("--collect", type=int, default=20)
    p.add_argument("--episodes", type=int, default=30)
    p.add_argument("--out", default="report.md")
    p.add_argument("--export-dir", default=None, help="also export the dataset in every available format")
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("convert", help="convert a dataset between formats")
    p.add_argument("src")
    p.add_argument("dst")
    p.add_argument("--from", dest="src_format", default=None, help="source format (default: auto)")
    p.add_argument("--to", dest="dst_format", default=None, help="destination format (default: auto)")
    p.set_defaults(func=cmd_convert)

    p = sub.add_parser("inspect", help="print dataset statistics and validation")
    p.add_argument("path")
    p.add_argument("--format", default=None)
    p.set_defaults(func=cmd_inspect)

    p = sub.add_parser("formats", help="list supported formats")
    p.set_defaults(func=cmd_formats)

    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
