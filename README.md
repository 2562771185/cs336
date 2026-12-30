# 从 0 到 10 造一个现代 LLM

从第一性原理出发，亲手跑通并拆解一个现代 LLM（Reasoning Agent / Multimodal）从 **0 → 1 → 10** 的完整诞生链路——**7 个纯静态交互式可视化网页 + 6 个 Mac MPS 真跑 PyTorch 实证脚本**，并以 Stanford CS336（Spring 2026）作为参考索引。

- **统一交互式主页**：[index.html](index.html)（本地浏览器直接打开，或开启 GitHub Pages 后访问 `https://2562771185.github.io/cs336/`）
- **参考课程**：<https://cs336.stanford.edu/>（本地视频 `videos/`、课件 `materials/lectures/` 与语料 `m0-minillm/data/` 均已 `.gitignore` 忽略）

---

## 0 → 1 → 10 七站全景实验室

| 站 | 主题 | 交互式网页 | Mac MPS 实测脚本 | 关键实测结论 |
| --- | --- | --- | --- | --- |
| **第 1 站** | 0→1 最小闭环（Attention / Causal Mask / Backprop / Sampling） | [stage1-blackbox.html](m0-minillm/stage1-blackbox.html) | [train.py](m0-minillm/train.py) | 3.22M 纯 PyTorch 60s 跑完 800 步，`val_loss 4.602 → 1.046`，中/英/日三语均跑通 |
| **第 2 站** | Tokenization（UTF-8 Bytes / Byte-level BPE / Token Tax） | [stage2-bpe.html](m0-minillm/stage2-bpe.html) | [stage2_bpe_lab.py](m0-minillm/stage2_bpe_lab.py) | 英文 BPE 比字符级省 `17.7×` Attention 算力；GPT-2 切中文触发 `6.59×` Token 税 |
| **第 3 站** | GPU Systems（Roofline / KV Cache / GQA / FlashAttention / 3D Parallelism） | [stage3-systems.html](m0-minillm/stage3-systems.html) | [stage3_kv_cache_lab.py](m0-minillm/stage3_kv_cache_lab.py) | KV Cache 数学等价 `1.67e-6` 提速 `2.49×`；同模型 Prefill `8,272` vs Decode `157 tok/s` |
| **第 4 站** | Data Engineering & Scaling Laws（Common Crawl / MinHash+LSH / Chinchilla） | [stage4-data-scaling.html](m0-minillm/stage4-data-scaling.html) | [stage4_data_scaling_lab.py](m0-minillm/stage4_data_scaling_lab.py) | 固定 `1.5×10¹³` FLOPs 下，0.12M (`val_loss=1.059`) 碾压欠训 8.97M (`2.342`) |
| **第 5 站** | Post-training（SFT Loss Masking / Tool Calling Harness / DPO / LoRA） | [stage5-posttraining.html](m0-minillm/stage5-posttraining.html) | [stage5_sft_tool_lab.py](m0-minillm/stage5_sft_tool_lab.py) | 604.9K 模型经 7.7s SFT + Python 计算器 Harness，Unseen 运算 `8/8 (100%)` |
| **第 6 站** | Deep Reasoning（Test-Time Compute / RLVR / GRPO / Aha Moment / Eval） | [stage6-reasoning.html](m0-minillm/stage6-reasoning.html) | [stage6_grpo_lab.py](m0-minillm/stage6_grpo_lab.py) | 零 SFT 纯 0/1 Verifier，Unseen Pass@1 从 `9.2% → 41.0%`，并复现 Entropy Collapse |
| **第 7 站** | 前沿架构三大杀器（RoPE / MoE 混合专家 / Vision-Language 多模态 VLM） | [stage7-modern-arch.html](m0-minillm/stage7-modern-arch.html) | [stage7_modern_arch_lab.py](m0-minillm/stage7_modern_arch_lab.py) | RoPE 平移误差 `8.58e-6`；MoE 激活 `33.4%` 算力；224×224 图片拼成 `(1, 208, 256)` 进 LLM |

---

## 本地运行方式

1. **浏览交互式网页**：直接用浏览器打开根目录 [index.html](index.html)（零依赖、纯静态、离线可用）。
2. **复现 Mac MPS 实测脚本**（需 PyTorch 环境，例如通过 `assignments/a1-basics` 的 `uv` 虚拟环境）：
   ```bash
   uv --directory assignments/a1-basics run python m0-minillm/train.py --steps 800
   uv --directory assignments/a1-basics run python m0-minillm/stage5_sft_tool_lab.py
   uv --directory assignments/a1-basics run python m0-minillm/stage7_modern_arch_lab.py
   ```

---

## 目录说明

| 路径 | 用途 |
| --- | --- |
| `index.html` | 7 站统一交互式主页索引（含全景架构图与本地学习进度追踪） |
| `m0-minillm/` | 7 个单文件交互实验室（`stage1`–`stage7`）+ 对应 PyTorch Mac MPS 实测脚本 |
| `assignments/a1-basics/` | Stanford CS336 官方 A1 作业骨架与单测（按需进阶参考） |
| `CHANGELOG.md` | 里程碑进展日志 |

---

## CS336 速查索引（按需查阅）

| 讲 | 主题 | 对应站 | 官方课件 |
| --- | --- | --- | --- |
| 1 | Overview, tokenization | 第 1 / 2 站 | [讲稿](https://cs336.stanford.edu/lectures/?trace=lecture_01) |
| 2 | PyTorch, resource accounting | 第 1 / 3 站 | [讲稿](https://cs336.stanford.edu/lectures/?trace=lecture_02) |
| 3 | Architectures, hyperparameters (RoPE / SwiGLU) | 第 1 / 7 站 | [幻灯片](https://github.com/stanford-cs336/lectures/blob/main/lecture_03.pdf) |
| 4 | Attention alternatives, MoE | 第 3 / 7 站 | [幻灯片](https://github.com/stanford-cs336/lectures/blob/main/lecture_04.pdf) |
| 5–8, 10 | GPUs, Triton/FlashAttention, Parallelism, Inference | 第 3 站 | [L6](https://cs336.stanford.edu/lectures/?trace=lecture_06) · [L7](https://cs336.stanford.edu/lectures/?trace=lecture_07) · [L10](https://cs336.stanford.edu/lectures/?trace=lecture_10) |
| 9, 11 | Scaling laws | 第 4 站 | [L9](https://github.com/stanford-cs336/lectures/blob/main/lecture_09.pdf) · [L11](https://github.com/stanford-cs336/lectures/blob/main/lecture_11.pdf) |
| 12 | Evaluation | 第 6 站 | [讲稿](https://cs336.stanford.edu/lectures/?trace=lecture_12) |
| 13–14 | Data sources, filtering, dedup, mixing | 第 4 站 | [L13](https://cs336.stanford.edu/lectures/?trace=lecture_13) · [L14](https://cs336.stanford.edu/lectures/?trace=lecture_14) |
| 15 | Mid/post-training (SFT / RLHF / DPO) | 第 5 站 | [幻灯片](https://github.com/stanford-cs336/lectures/blob/main/lecture_15.pdf) |
| 16 | Post-training: RLVR / GRPO | 第 6 站 | [幻灯片](https://github.com/stanford-cs336/lectures/blob/main/lecture_16.pdf) |
| 17 | Alignment: multimodality (VLM) | 第 7 站 | [讲稿](https://cs336.stanford.edu/lectures/?trace=lecture_17) |
