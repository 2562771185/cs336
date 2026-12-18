# CS336 学习仓库

Stanford CS336《Language Modeling from Scratch》Spring 2026 自学记录。

- 目标：亲手实现并理解 LLM 从 0 到 1 的核心链路（分词 → 模型 → 训练 → 系统优化 → 缩放 → 数据 → 对齐），能在面试中讲清楚。
- 官网：<https://cs336.stanford.edu/>
- 双语视频：`videos/`（软链接到 `/Users/jhzz/personal/youtube/CS`，不进 git）

## 目录

| 路径 | 放什么 |
| --- | --- |
| `lectures/NN-主题/notes.md` | 每讲笔记，按 `lectures/_template.md` 写 |
| `lectures/NN-主题/explainer.html` | 本讲的互动讲解页：可以拖、可以点的小实验，浏览器直接打开 |
| `assignments/aN-*/` | 官方作业代码 + 我的实现。上游版本见下表 |
| `interview/README.md` | 面试题库，按主题汇总，每题标注出处讲次 |
| `CHANGELOG.md` | 按日期的学习日志 |

## 路线与进度

作业是主线，讲座为作业服务。状态：⬜ 未开始 / 🟡 进行中 / ✅ 完成。

| 讲 | 主题 | 对应作业 | 状态 |
| --- | --- | --- | --- |
| 1 | Overview, tokenization | A1 | 🟡 |
| 2 | PyTorch (einops), resource accounting | A1 | ⬜ |
| 3 | Architectures, hyperparameters | A1 | ⬜ |
| 4 | Attention alternatives, MoE | A1 | ⬜ |
| 5 | GPUs, TPUs | A2 | ⬜ |
| 6 | Kernels, Triton | A2 | ⬜ |
| 7 | Parallelism | A2 | ⬜ |
| 8 | Parallelism | A2 | ⬜ |
| 9 | Scaling laws | A3 | ⬜ |
| 10 | Inference | — | ⬜ |
| 11 | Scaling laws | A3 | ⬜ |
| 12 | Evaluation | — | ⬜ |
| 13 | Data (sources, datasets) | A4 | ⬜ |
| 14 | Data (filtering, dedup, mixing) | A4 | ⬜ |
| 15 | Mid/post-training (SFT/RLHF) | A5 | ⬜ |
| 16 | Post-training: RLVR | A5 | ⬜ |
| 17 | Alignment: multimodality | — | ⬜ |
| G | Guest: Dan Fu | — | ⬜ |

| 作业 | 内容 | 上游 | 状态 |
| --- | --- | --- | --- |
| A1 Basics | BPE 分词器、Transformer、AdamW、训练循环，在 TinyStories 上训练 | [assignment1-basics](https://github.com/stanford-cs336/assignment1-basics) @ `a158843` (26.0.3) | ⬜ |
| A2 Systems | Profiling、Triton FlashAttention2、DDP / 分片优化器 | [assignment2-systems](https://github.com/stanford-cs336/assignment2-systems) | ⬜ |
| A3 Scaling | 组件消融、拟合 scaling law | [assignment3-scaling](https://github.com/stanford-cs336/assignment3-scaling) | ⬜ |
| A4 Data | Common Crawl 过滤、去重 | [assignment4-data](https://github.com/stanford-cs336/assignment4-data) | ⬜ |
| A5 Alignment | SFT、GRPO 数学推理，可选 DPO | [assignment5-alignment](https://github.com/stanford-cs336/assignment5-alignment) | ⬜ |

后续作业到时再拉取，拉取时去掉上游 `.git`，在上表记下 commit。

## 学习方式

1. 看视频，打开本讲的 `explainer.html` 玩一遍实验，再按模板写笔记，最后写 3 道自测题，同步进 `interview/`。
   - 哪个概念看不懂，就要一个互动讲解页：一节一个概念，每节一个能动手改的实验，先给结论再给图，结尾附自测题。
2. 作业代码自己写。AI 按作业目录里的 `AGENTS.md` 当助教：讲概念、问引导问题、review，不代写。
3. 本地 Mac 跑单测和小规模实验；训练、Triton、多卡上 GPU 机器。
