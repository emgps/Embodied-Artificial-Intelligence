from __future__ import annotations

from embodiedkit import RandomPolicy, ReachEnv, StagedPolicy, evaluate
from embodiedkit.report import render_markdown, svg_bar_chart


def test_render_markdown_contains_sections():
    policy = StagedPolicy(RandomPolicy(seed=0), stage_delays_ms={"perception": 0.0, "encoder": 0.0, "control": 0.0})
    result = evaluate(policy, ReachEnv(seed=1), num_episodes=4)
    offline = {"action_mse": 0.5, "action_nll": 1.2, "num_transitions": 100}
    md = render_markdown(result, offline=offline, title="T")
    assert md.startswith("# T")
    assert "success_rate" in md
    assert "action_mse" in md
    assert "Stage profiling" in md
    assert "Failure analysis" in md
    assert "<svg" in md  # inline latency chart


def test_svg_bar_chart_empty():
    assert svg_bar_chart("t", {}) == ""


def test_render_without_stage_data():
    result = evaluate(RandomPolicy(seed=0), ReachEnv(seed=1), num_episodes=3)
    md = render_markdown(result)
    assert "No per-stage data" in md
