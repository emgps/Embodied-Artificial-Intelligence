"""命令行入口：python -m epe {online,offline,demo} ..."""
from __future__ import annotations

import argparse
from pathlib import Path

from .dataset import EpisodeDataset
from .envs import ReachEnv
from .policy import Policy, RandomPolicy, ScriptedReachPolicy, ZeroPolicy
from .profiling import StagedPolicy
from .report import render_markdown
from .runner import evaluate, evaluate_offline


def _make_policy(name: str, seed: int) -> Policy:
    if name == "random":
        return RandomPolicy(seed=seed)
    if name == "zero":
        return ZeroPolicy()
    if name == "scripted":
        return ScriptedReachPolicy()
    if name == "staged":
        return StagedPolicy(RandomPolicy(seed=seed))
    raise ValueError(f"unknown policy: {name}")


def cmd_online(args: argparse.Namespace) -> None:
    env = ReachEnv(seed=args.seed)
    policy = _make_policy(args.policy, args.seed)
    result = evaluate(policy, env, num_episodes=args.episodes)
    report = render_markdown(result, title=f"Online Evaluation — {args.policy}")
    print(report)
    if args.out:
        Path(args.out).write_text(report, encoding="utf-8")
        print(f"\n[saved] {args.out}")


def cmd_offline(args: argparse.Namespace) -> None:
    env = ReachEnv(seed=args.seed)
    teacher = ScriptedReachPolicy()
    dataset = EpisodeDataset.from_policy(env, teacher, num_episodes=args.collect)
    problems = dataset.validate()
    print(f"dataset: {len(dataset)} episodes, {dataset.num_transitions} transitions, valid={not problems}")
    for p in problems:
        print("  !", p)

    student = _make_policy(args.policy, args.seed)
    metrics = evaluate_offline(student, dataset)
    print("\n## Offline metrics")
    for k, v in metrics.items():
        print(f"- {k}: {v:.4f}")

    if args.out:
        env2 = ReachEnv(seed=args.seed)
        online = evaluate(_make_policy(args.policy, args.seed), env2, num_episodes=args.episodes)
        report = render_markdown(online, offline=metrics, title=f"Offline+Online — {args.policy}")
        Path(args.out).write_text(report, encoding="utf-8")
        print(f"\n[saved] {args.out}")


def cmd_demo(args: argparse.Namespace) -> None:
    """跑一整套：采集数据 -> 离线评测 -> 在线评测 -> 生成报告。"""
    env = ReachEnv(seed=args.seed)
    dataset = EpisodeDataset.from_policy(env, ScriptedReachPolicy(), num_episodes=args.collect)
    print(f"[demo] collected {len(dataset)} episodes / {dataset.num_transitions} transitions")

    policy = _make_policy(args.policy, args.seed)
    offline = evaluate_offline(policy, dataset)
    online = evaluate(_make_policy(args.policy, args.seed), ReachEnv(seed=args.seed), num_episodes=args.episodes)
    report = render_markdown(online, offline=offline, title="EPE Demo Report")

    out = Path(args.out or "report.md")
    out.write_text(report, encoding="utf-8")
    print(f"[demo] report saved to {out}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="epe", description="Embodied Policy Evaluation toolkit")
    parser.add_argument("--seed", type=int, default=0)
    sub = parser.add_subparsers(dest="command", required=True)

    p_online = sub.add_parser("online", help="仿真环境在线评测")
    p_online.add_argument("--policy", default="random", choices=["random", "zero", "scripted", "staged"])
    p_online.add_argument("--episodes", type=int, default=50)
    p_online.add_argument("--out", default=None)
    p_online.set_defaults(func=cmd_online)

    p_offline = sub.add_parser("offline", help="数据集离线评测")
    p_offline.add_argument("--policy", default="random", choices=["random", "zero", "scripted", "staged"])
    p_offline.add_argument("--collect", type=int, default=20)
    p_offline.add_argument("--episodes", type=int, default=50)
    p_offline.add_argument("--out", default=None)
    p_offline.set_defaults(func=cmd_offline)

    p_demo = sub.add_parser("demo", help="一键跑完整流程并生成报告")
    p_demo.add_argument("--policy", default="staged", choices=["random", "zero", "scripted", "staged"])
    p_demo.add_argument("--collect", type=int, default=20)
    p_demo.add_argument("--episodes", type=int, default=30)
    p_demo.add_argument("--out", default="report.md")
    p_demo.set_defaults(func=cmd_demo)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
