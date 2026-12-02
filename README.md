# EPE — Embodied Policy Evaluation

一个轻量、**零依赖（仅 NumPy）**、CPU 可跑的具身智能**策略评测与失败分析**工具包。

它把一条机器人策略的评测链路——**离线指标 → 仿真任务 → 延迟剖析 → 失败分析**——
统一成一套可复用、可扩展的框架：既能在 CPU 上做快速迭代，也能无缝接入
LIBERO / SimplerEnv / LeRobot 等真实基准与 OpenVLA / SmolVLA / ACT 等真实策略。

> 做这个项目的初衷：具身智能岗位面试考的不是「你会背几个模型名」，而是**能否把一条
> VLA 链路从数据到部署跑通，并用指标证明可迭代**。EPE 就是这条链路的「度量衡」。

## 特性

- **统一 `Policy` 接口** —— 任何 `predict(obs) -> action` 的策略都能接入（VLA / 模仿学习 / RL）。
- **三层评测** —— 离线指标（action MSE / NLL）、仿真任务（成功率 / 回报 / 步数）、系统（延迟）。
- **延迟剖析** —— 把「相机 → 编码 → 推理 → 控制」各阶段耗时拆开统计（面试高频考点）。
- **失败分析 + 报告** —— 一键生成 Markdown 报告，含内联 SVG 延迟图，零绘图依赖。
- **数据管线工具** —— episode 采集、合法性校验（质量门禁）、`.npz` 读写。
- **纯 CPU / 零重依赖** —— 装个 NumPy 就能跑，适合当 CI 冒烟测试与教学起点。

## 快速开始

```bash
pip install -r requirements.txt
pip install -e .          # 让 `import epe` 与 `epe` 命令行全局可用

python examples/run_demo.py     # 端到端 Demo：采集 -> 离线评测 -> 在线评测 -> 报告
pytest -q                       # 运行单元测试
```

### 命令行

```bash
# 在线评测：用启发式专家策略在仿真环境里跑 50 个 episode
epe online --policy scripted --episodes 50 --out report.md

# 一键 Demo：采集数据 + 离线/在线评测 + 生成带延迟剖析的报告
epe demo --policy staged --out report.md
```

可用 `--policy`：`scripted`（专家基线）、`random`（随机）、`zero`（不动）、`staged`（带分阶段延迟）。

### 编程接口

```python
from epe import ReachEnv, ScriptedReachPolicy, evaluate, render_markdown

env = ReachEnv(seed=0)
result = evaluate(ScriptedReachPolicy(), env, num_episodes=50)
print(result.success_rate, result.latency["mean"])
print(render_markdown(result))
```

## 项目结构

```
epe/
  policy.py      # Policy 基类 + 内置策略（Random / Zero / Scripted / Replay）
  envs.py        # 极简 2D 到达任务（CPU Demo 基准）
  dataset.py     # episode 数据集：采集 / 校验 / 读写 / 扁平化
  metrics.py     # 成功率、action MSE / NLL、延迟统计
  profiling.py   # StagedPolicy：分阶段延迟剖析
  runner.py      # 在线 / 离线评测主循环
  report.py      # Markdown + 内联 SVG 报告
  cli.py         # 命令行入口（python -m epe ...）
examples/run_demo.py
tests/           # 17 个单元测试，pytest
```

## 接入真实基准（重点）

框架本身与环境、策略解耦。接入真实实验只需两步。

### 1) 把真实基准包装成 `reset()/step()` 环境

```python
class LiberoEnv:
    def __init__(self, suite="libero_spatial"):
        from libero.libero import benchmark
        self.task = benchmark.get_benchmark_dict()[suite]().get_task(0)

    def reset(self):
        raw = self.env.reset()
        return {"state": raw["robot_state"], "goal": raw["goal"],
                "image": raw["agentview_image"]}

    def step(self, action):                      # 返回 StepResult 同构对象
        obs, reward, done, info = self.env.step(action)
        return StepResult(obs={...}, reward=reward, done=done,
                          info={"distance": ..., "success": info["success"]})
```

### 2) 把真实策略包装成 `Policy`

```python
class OpenVLAPolicy:
    action_dim = 7
    def __init__(self, ckpt="openvla/openvla-7b"):
        from transformers import AutoModelForVision2Seq, AutoProcessor
        self.proc = AutoProcessor.from_pretrained(ckpt)
        self.model = AutoModelForVision2Seq.from_pretrained(ckpt, device_map="auto")

    def predict(self, obs):
        inputs = self.proc(obs["image"], "pick up the cube").to(self.model.device)
        action = self.model.generate(inputs)      # (action_dim,)
        return action
```

> 同样的方式可对接 `SmolVLA` / `π0`（LeRobot）、`ACT` / `Diffusion Policy`、以及
> ManiSkill / SimplerEnv / RoboTwin 等基准。

## 这个项目练到了哪些岗位关键词

| JD 常见要求 | 本项目对应实现 |
| --- | --- |
| Python / NumPy / 工程规范 | 全仓纯 Python，含类型标注、CLI、单元测试 |
| 策略评测 / Benchmark | `metrics.py` + `runner.py`（成功率、离线指标） |
| 延迟剖析 / 实时性 | `profiling.py`（相机→编码→推理→控制分段耗时） |
| 数据集与数据管线 | `dataset.py`（采集、校验门禁、格式读写） |
| 可复现实验 | 固定 seed、报告产物、pytest 冒烟 |
| 失败分析 | `report.py`（失败 episode 统计与最差样本） |

## Roadmap

- [ ] LIBERO / SimplerEnv 真实基准 adapter
- [ ] OpenVLA / SmolVLA / LeRobot 策略 wrapper（HuggingFace）
- [ ] LeRobot Dataset v2 / RLDS 数据导入
- [ ] 失败 episode 的观测序列回放可视化
- [ ] GitHub Actions CI

## License

MIT
