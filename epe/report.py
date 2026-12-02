"""把评测结果渲染成 Markdown 报告（含内联 SVG 延迟图，零依赖）。"""
from __future__ import annotations

from .runner import EvalResult


def _svg_bar_chart(title: str, data: dict[str, float], unit: str = "ms") -> str:
    """生成一个极简内联 SVG 横向柱状图，可直接嵌入 Markdown。"""
    if not data:
        return ""
    items = list(data.items())
    max_v = max(v for _, v in items) or 1.0
    bar_h, gap, label_w, chart_w = 26, 10, 110, 420
    height = len(items) * (bar_h + gap) + 50
    rows = []
    for i, (name, value) in enumerate(items):
        y = 40 + i * (bar_h + gap)
        w = max(2.0, chart_w * (value / max_v))
        rows.append(
            f'<text x="0" y="{y + 18}" font-size="13" fill="#333">{name}</text>'
            f'<rect x="{label_w}" y="{y}" width="{w:.1f}" height="{bar_h}" fill="#4c8bf5" rx="3"/>'
            f'<text x="{label_w + w + 8:.1f}" y="{y + 18}" font-size="12" fill="#555">'
            f"{value:.2f}{unit}</text>"
        )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{label_w + chart_w + 120}" '
        f'height="{height}" role="img" aria-label="{title}">'
        f'<text x="0" y="24" font-size="15" font-weight="600" fill="#111">{title}</text>'
        + "".join(rows)
        + "</svg>"
    )


def render_markdown(
    result: EvalResult,
    offline: dict[str, float] | None = None,
    title: str = "Embodied Policy Evaluation Report",
) -> str:
    lines: list[str] = [f"# {title}", ""]
    lines += [
        f"- **Policy**: `{result.policy_name}`",
        f"- **Env**: `{result.env_name}`",
        f"- **Episodes**: {result.num_episodes}",
        "",
        "## 1. 仿真任务指标 (Online)",
        "",
        "| 指标 | 数值 |",
        "| --- | --- |",
        f"| 任务成功率 success_rate | **{result.success_rate:.3f}** |",
        f"| 平均回报 avg_return | {result.avg_return:.4f} |",
        f"| 平均步数 avg_steps | {result.avg_steps:.2f} |",
        "",
    ]

    if offline:
        lines += [
            "## 2. 离线指标 (Offline)",
            "",
            "| 指标 | 数值 |",
            "| --- | --- |",
            f"| 动作 MSE action_mse | {offline.get('action_mse', float('nan')):.4f} |",
            f"| 动作 NLL action_nll | {offline.get('action_nll', float('nan')):.4f} |",
            f"| 转移数 num_transitions | {int(offline.get('num_transitions', 0))} |",
            "",
        ]

    lines += [
        "## 3. 端到端延迟 (Latency)",
        "",
        "| 指标 | mean | p50 | p90 | p95 | max |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    lat = result.latency
    lines.append(
        f"| 单步推理 (ms) | {lat['mean']:.2f} | {lat['p50']:.2f} | {lat['p90']:.2f} | "
        f"{lat['p95']:.2f} | {lat['max']:.2f} |"
    )
    lines += ["", "## 4. 分阶段延迟剖析 (Stage Profiling)", ""]
    if result.stage_latency:
        lines += ["| 阶段 | mean (ms) | 占比 |", "| --- | --- | --- |"]
        total = sum(s["mean"] for s in result.stage_latency.values()) or 1.0
        for name, stats in result.stage_latency.items():
            lines.append(f"| {name} | {stats['mean']:.2f} | {stats['mean'] / total * 100:.1f}% |")
        lines += ["", _svg_bar_chart("Stage latency (mean, ms)", {k: v["mean"] for k, v in result.stage_latency.items()}), ""]
    else:
        lines += ["_未使用 StagedPolicy，无分阶段数据。_", ""]

    lines += [
        "## 5. 失败分析 (Failure Analysis)",
        "",
    ]
    failures = [e for e in result.episodes if not e.success]
    if failures:
        worst = min(failures, key=lambda e: e.final_distance)
        lines += [
            f"- 失败 episode 数: **{len(failures)} / {result.num_episodes}**",
            f"- 最差终止距离: {worst.final_distance:.4f}",
            f"- 失败 episode 平均步数: {sum(e.steps for e in failures) / len(failures):.2f}",
            "",
        ]
    else:
        lines += ["- 全部 episode 成功，无失败样本。", ""]

    return "\n".join(lines)
