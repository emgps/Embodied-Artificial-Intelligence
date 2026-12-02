"""端到端使用示例：采集数据 -> 离线评测 -> 在线评测 -> 生成报告。

运行:
    python examples/run_demo.py
产物:
    examples/report.md  （含内联 SVG 延迟图的 Markdown 报告）
"""
from __future__ import annotations

from pathlib import Path

from epe import (
    RandomPolicy,
    ReachEnv,
    ScriptedReachPolicy,
    evaluate,
    evaluate_offline,
    render_markdown,
)
from epe.dataset import EpisodeDataset
from epe.profiling import StagedPolicy


def main() -> None:
    seed = 0

    # 1) 用「专家策略」采集一批演示数据（模拟遥操作/演示采集）
    env = ReachEnv(seed=seed)
    dataset = EpisodeDataset.from_policy(env, ScriptedReachPolicy(), num_episodes=20)
    print(f"[1] collected {len(dataset)} episodes / {dataset.num_transitions} transitions")

    # 2) 离线评测：把待测策略与数据集里的 ground-truth 动作比较
    policy = StagedPolicy(RandomPolicy(seed=seed))
    offline = evaluate_offline(policy, dataset)
    print(f"[2] offline: action_mse={offline['action_mse']:.4f} nll={offline['action_nll']:.4f}")

    # 3) 在线评测：在仿真环境里 rollout，统计成功率与延迟
    online = evaluate(StagedPolicy(RandomPolicy(seed=seed)), ReachEnv(seed=seed), num_episodes=30)
    print(f"[3] online: success_rate={online.success_rate:.3f} latency_mean={online.latency['mean']:.2f}ms")

    # 4) 生成 Markdown 报告
    report = render_markdown(online, offline=offline, title="EPE Demo Report")
    out = Path(__file__).parent / "report.md"
    out.write_text(report, encoding="utf-8")
    print(f"[4] report saved -> {out}")


if __name__ == "__main__":
    main()
