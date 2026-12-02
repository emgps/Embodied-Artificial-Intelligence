"""Render an :class:`~embodiedkit.runner.EvalResult` to a Markdown report.

The report contains the three evaluation layers plus a failure analysis, and an
inline SVG bar chart for the per-stage latency (zero plotting dependencies, so
it renders on GitHub and in terminals alike).
"""
from __future__ import annotations

from .runner import EvalResult

__all__ = ["render_markdown", "svg_bar_chart"]


def svg_bar_chart(title: str, data: dict[str, float], unit: str = "ms") -> str:
    """Return a minimal inline SVG horizontal bar chart (embeddable in Markdown)."""
    if not data:
        return ""
    items = list(data.items())
    max_v = max(v for _, v in items) or 1.0
    bar_h, gap, label_w, chart_w = 26, 10, 130, 420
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
        "## 1. Task metrics (online)",
        "",
        "| metric | value |",
        "| --- | --- |",
        f"| success_rate | **{result.success_rate:.3f}** |",
        f"| avg_return | {result.avg_return:.4f} |",
        f"| avg_steps | {result.avg_steps:.2f} |",
        "",
    ]

    if offline:
        lines += [
            "## 2. Learning metrics (offline)",
            "",
            "| metric | value |",
            "| --- | --- |",
            f"| action_mse | {offline.get('action_mse', float('nan')):.4f} |",
            f"| action_nll | {offline.get('action_nll', float('nan')):.4f} |",
            f"| num_transitions | {int(offline.get('num_transitions', 0))} |",
            "",
        ]

    lines += [
        "## 3. End-to-end latency",
        "",
        "| metric | mean | p50 | p90 | p95 | max |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    lat = result.latency
    lines.append(
        f"| per-step (ms) | {lat['mean']:.2f} | {lat['p50']:.2f} | {lat['p90']:.2f} | "
        f"{lat['p95']:.2f} | {lat['max']:.2f} |"
    )
    lines += ["", "## 4. Stage profiling", ""]
    if result.stage_latency:
        lines += ["| stage | mean (ms) | share |", "| --- | --- | --- |"]
        total = sum(s["mean"] for s in result.stage_latency.values()) or 1.0
        for name, stats in result.stage_latency.items():
            lines.append(f"| {name} | {stats['mean']:.2f} | {stats['mean'] / total * 100:.1f}% |")
        lines += [
            "",
            svg_bar_chart("Stage latency (mean, ms)", {k: v["mean"] for k, v in result.stage_latency.items()}),
            "",
        ]
    else:
        lines += ["_No per-stage data (policy is not a `StagedPolicy`)._", ""]

    lines += ["## 5. Failure analysis", ""]
    failures = [e for e in result.episodes if not e.success]
    if failures:
        worst = min(failures, key=lambda e: (e.final_distance if e.final_distance == e.final_distance else float("inf")))
        lines += [
            f"- failed episodes: **{len(failures)} / {result.num_episodes}**",
            f"- worst final distance: {worst.final_distance:.4f}",
            f"- mean steps on failure: {sum(e.steps for e in failures) / len(failures):.2f}",
            "",
        ]
    else:
        lines += ["- all episodes succeeded.", ""]

    return "\n".join(lines)
