# embodiedkit

**A CPU-first evaluation & data toolkit for embodied AI / robot policies.**

[![CI](https://github.com/your-org/embodiedkit/actions/workflows/ci.yml/badge.svg)](https://github.com/your-org/embodiedkit/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Robot learning has two boring-but-critical problems that nobody wants to own:

1. **Data lives in a zoo of formats.** HDF5, JSONL, Parquet, LeRobot v2, RLDS, …
   Moving between them is copy-pasted, half-broken `pandas` glue.
2. **"How good is my policy?" has no single answer.** You have an offline action
   error, a simulated success rate, and a real-world latency budget — and they
   live in three different scripts.

`embodiedkit` owns both: one canonical schema for episodes, converters to/from
every common format, and a unified evaluation harness that reports all three
layers (learning / task / system) with latency profiling and failure analysis.

It is **small, NumPy-first, and runs on CPU** — so it works as a CI gate, a
teaching tool, and the "measurement layer" of a research repo, without a GPU or
a robot.

```bash
pip install embodiedkit            # core (NumPy only)
pip install "embodiedkit[all]"     # + hdf5 / parquet / lerobot support
```

---

## 1. Convert data between formats

Dataset conversion should be one command, not a weekend.

```bash
embodiedkit convert droid.h5 droid.parquet
embodiedkit convert libero.npz ./lerobot_dataset --to lerobot
embodiedkit convert rollouts.jsonl rollouts.parquet --from jsonl --to parquet
```

| format | extension / layout | round-trips |
| --- | --- | --- |
| `npz` | `.npz` (compressed, self-describing) | ✅ |
| `jsonl` | `.jsonl` / `.ndjson`, one episode per line | ✅ |
| `hdf5` | `.h5` / `.hdf5`, one group per episode | ✅ |
| `parquet` | `.parquet`, flat frame table + schema metadata | ✅ |
| `lerobot` | a [LeRobot v2](https://github.com/huggingface/lerobot) directory (`meta/info.json`, `meta/episodes.jsonl`, `data/chunk-000/…`) | ✅ |

```python
from embodiedkit import EpisodeDataset
from embodiedkit import formats

ds = EpisodeDataset.load("droid.h5")
ds.save("droid_lerobot", fmt="lerobot")   # write a LeRobot v2 dataset
formats.convert("a.npz", "b.parquet")     # or convert in one call
print(ds.stats())                         # episodes / transitions / action stats
print(ds.validate())                      # a data-quality gate, [] means healthy
```

## 2. Evaluate a policy

Point it at any policy and any environment, get a report that covers all three
evaluation layers — plus where the time actually goes.

```bash
embodiedkit demo --policy staged --out report.md       # full pipeline, no deps
embodiedkit online --policy scripted --episodes 100     # simulated roll-outs
embodiedkit offline --policy mock --collect 50          # offline action error
embodiedkit inspect dataset.h5                          # dataset stats + validation
```

```python
from embodiedkit import ReachEnv, ScriptedReachPolicy, StagedPolicy, evaluate, render_markdown

result = evaluate(StagedPolicy(ScriptedReachPolicy()), ReachEnv(seed=0), num_episodes=50)
print(result.success_rate, result.latency["mean"], result.stage_latency)
print(render_markdown(result))     # Markdown + inline SVG latency chart
```

The report has five sections, matching how embodied work is actually reviewed:

| section | metric | why it matters |
| --- | --- | --- |
| 1. Task (online) | `success_rate`, `avg_return`, `avg_steps` | did the policy *do the task*? |
| 2. Learning (offline) | `action_mse`, `action_nll` | standard "offline error" column |
| 3. System | per-step latency `mean/p50/p90/p95/max` | real-time feasibility |
| 4. Stage profiling | `perception → encoder → inference → control` | **where** the milliseconds go |
| 5. Failure analysis | worst distance, failure rate, mean steps | what to fix next |

Stage profiling is the part interviewers ask about and most repos skip: wrap any
policy in `StagedPolicy` and the toolkit breaks per-step latency into the
`camera → encoder → inference → control` segments for you.

## Why not just …?

| | embodiedkit |
| --- | --- |
| `pandas`/`h5py` scripts | a **canonical schema** + N×N format converters, validated and tested |
| [LeRobot](https://github.com/huggingface/lerobot) | complementary — we *read & write* LeRobot v2 datasets, and add the evaluation/report layer on top |
| benchmark harnesses (LIBERO, SimplerEnv) | they ship one environment; we give you a **policy-agnostic** loop you plug those into |
| ad-hoc `eval.py` | three-layer metrics + latency profiling + a report, out of the box |

## Extending it: everything is a registry

The toolkit only ever talks to two tiny contracts — `predict(obs) -> action`
and `reset()/step()` — so real backends drop in by name.

```python
from embodiedkit import POLICIES, ENVS, Policy

@POLICIES.register("my-vla")
class MyVLA(Policy):
    action_dim = 7
    def predict(self, obs):
        return self.model(obs["image"], self.instruction)

@ENVS.register("libero")
class LiberoEnv:
    def reset(self): ...                      # -> obs dict
    def step(self, action): ...               # -> StepResult(obs, reward, done, info)
```

A `HuggingFaceVLA` adapter is included for wrapping real checkpoints
(OpenVLA, SmolVLA, π0, …) — `transformers`/`torch` are imported lazily, so the
core package stays dependency-free.

## Project layout

```
embodiedkit/
  registry.py    # the tiny Registry used by every extension point
  dataset.py     # canonical Episode / EpisodeDataset schema + validation + stats
  formats.py     # npz / jsonl / hdf5 / parquet / lerobot v2  <->  canonical schema
  env.py         # StepResult contract + a CPU 2D reaching task for demos/CI
  policy.py      # Policy contract + zero/random/scripted/replay/callable baselines
  models.py      # VLA interface: MockVLA (CPU) + HuggingFaceVLA adapter
  metrics.py     # success rate, action MSE / NLL, latency stats
  profiling.py   # StagedPolicy: per-stage latency profiler
  runner.py      # evaluate() / evaluate_offline()
  report.py      # Markdown report + inline SVG latency chart
  cli.py         # python -m embodiedkit {convert,online,offline,demo,inspect,formats}
examples/quickstart.py
tests/           # pytest, covers data conversion, evaluation, CLI
```

## Install & test

```bash
git clone https://github.com/your-org/embodiedkit && cd embodiedkit
pip install -e ".[dev]"
pytest -q
python examples/quickstart.py
```

## Roadmap

- [ ] RLDS / TFDS reader (Open X-Embodiment)
- [ ] Adapters for LIBERO / SimplerEnv / ManiSkill environments
- [ ] LeRobot checkpoint inference adapter
- [ ] Failure-episode observation replay (HTML)
- [ ] Multi-policy leaderboard command

## Contributing

Issues and PRs are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT — see [LICENSE](LICENSE).
