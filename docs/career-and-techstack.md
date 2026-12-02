# 具身智能实习：岗位筛选 · 技术栈汇总 · 项目规划

> 适用画像：北航软工大三 · 日常实习 · 北京为主。
> 结论先行：以「工程/Infra + 算法复现」为切入点，而非纯研究岗。

## 一、岗位筛选（匹配度排序）

### 第一梯队：北京 · 本科可投 · 日常实习

| 公司/团队 | 方向 | 备注 |
| --- | --- | --- |
| 北京智源人工智能研究院 (BAAI) | UMI&VLA、VLA/世界模型、具身安全 | 明确招实习，科研+工程并重 |
| 蚂蚁天玑实验室 | 具身智能、遥操作数据 | 北京，工程导向 |
| 小米机器人 | 具身操作算法研究 | 实习友好，背书强 |
| 北京人形机器人创新中心 | 世界模型 / 具身强化学习 | 国家队平台 |
| 自变量机器人 (X²Robotics) | 具身理解与推理 / 后训练 RL / 具身 Agent | Base 深圳/北京 |
| 深诣机器人 | 大模型 / Infra / 数据 / RL / 仿真 | Base 北京 |
| 阶跃星辰 基模团队 | 具身机器人方向 | 上海/北京 |
| 中科院软件所 | 具身智能 / 世界模型 | 支持远程，软工对口 |
| 地平线具身智能实验室 / 地瓜机器人 | 世界模型 / 人形 Agent 算法 | 北京/上海 |
| 星忆智能（清华系数据团队） | 具身数据 | 数据基建，软工友好 |
| 光轮智能 | 具身智能算法 / 嵌入式开发 | 本科明确可投 |

### 第二梯队：北京高校实验室（科研实习，门槛灵活）

北大董豪组、北大工业具身智能实验室 PI-Lab、北大大数据国家实验室、清华 AIR / 具身项目、
清华叉院高阳组。优势：不卡学历、看重复现能力，可作为「实验室 → 大厂算法实习」的跳板。

### 备选：可远程 / 其他城市

上海人工智能实验室具身智能中心（明确本科可投）、腾讯 Robotics X（深圳）、
深圳理工大学具身智能实验室（本科大三+）、京东探索研究院（多模态数据/算法实习）。

> 岗位来源：Xbotics 具身智能社区招贤榜（实时更新）与官方渠道。
> **「是否接受本科 + 日常实习每周天数」务必投递前与 HR 确认** —— 同一公司不同组差异大。

## 二、技术栈汇总（按 JD 频次 + 补强优先级）

**① 基座（软工已有大部分）**
`Python` · `PyTorch` · `Linux` · `Git` · `NumPy` · `Docker` · `WandB` · 英文论文阅读

**② 机器人工程层（最高优先级）**
- `ROS / ROS2`（节点/话题/TF）、`MoveIt`
- 运动学/动力学：`IK/FK`、`pinocchio`
- 仿真：`MuJoCo`（入门首选）、`Isaac Sim / Isaac Lab`、`Gazebo`、`PyBullet`、`ManiSkill`
- 感知：相机标定、6D 位姿估计、`Open3D`、`OpenCV`

**③ 算法层（选 1–2 个深挖）**
- 模仿学习（最易上手）：`ACT`、`Diffusion Policy`、行为克隆 BC
- VLA（最热）：`OpenVLA`、`π0 / π0.5`、`GR00T N1.5`、`SmolVLA`、`RDT`
- 强化学习：`PPO / SAC / GRPO`、域随机化 `Sim2Real`、`LIBERO / Meta-World` benchmark
- 数据：`LeRobot` Dataset、`RLDS`、`HDF5`、遥操作采集、`UMI`

**④ 加分项**
真机部署（`TensorRT / ONNX`）、延迟剖析（相机→编码→推理→控制）、数据闭环、
端到端评测、开源贡献 / 榜单 / 复现报告。

**记忆点**：面试考的是能否把「数据 → 训练 → 离线评测 → 仿真闭环 → 失败分析」跑通并用指标证明可迭代。

## 三、开源项目规划

| 项目 | 内容 | 门槛 | 优先级 |
| --- | --- | --- | --- |
| **embodiedkit 具身评测 & 数据工具包**（本仓库） | 多格式互转（npz/jsonl/hdf5/parquet/LeRobot v2）+ 统一策略评测（三层指标 + 延迟剖析 + 失败分析） | 低（CPU） | ★★★ 已实现 |
| VLA 复现与微调 | LIBERO 上复现/微调 SmolVLA / OpenVLA，含消融 | 中高（GPU） | ★★★ |
| 低成本真机模仿学习 | LeRobot + SO-101，采集→ACT/Diffusion Policy→部署 | 需硬件 | ★★ |
| 仿真 RL + Sim2Real | Isaac Lab / MuJoCo 训练策略 + 域随机化迁移 | 高 | ★★ |

**建议路径**：先做 **embodiedkit（工程力）** → 再做 **VLA 复现（算法深度）** → 有预算补 **真机**。

## 参考来源

- [Xbotics 具身智能社区招贤榜](https://github.com/Xbotics-Embodied-AI-club/Xbotics-Embodied-AI-Job)
- [上海人工智能实验室 具身智能中心招聘](https://www.shlab.org.cn/news/5444021)
- [Datawhale every-embodied 具身智能学习库](https://github.com/datawhalechina/every-embodied)
- [LeRobot (Hugging Face)](https://github.com/huggingface/lerobot)
