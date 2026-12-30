# CHANGELOG

## 2026-12-18
- chore: 初始化学习仓库：README 路线与进度表、讲座笔记模板、面试题库骨架、git 仓库
- chore: 引入官方 assignment1-basics @ a158843 (26.0.3) 到 assignments/a1-basics
- docs: 开始第 1 讲笔记（Overview, Tokenization）
- chore: 克隆官方课件到 materials/lectures（不进 git），README 进度表加课件链接与"主学"列
- docs: CS336 自学台网站 spec（docs/specs/2026-12-18-cs336-site.md）与定稿原型（site/design/）
- feat: 第 1 讲互动讲解页 explainer.html：四种切法对比、BPE 逐步训练、编码新句子、压缩率 vs 词表大小曲线、自测题

## 2026-12-23
- docs: 重构 README 路线图，从“17 讲打卡表”切换为“0→1→10 造模型里程碑（M0–M6）”，CS336 降级为按需速查索引，暂停网站/explainer 等脚手架
- feat: 新增极速 0→1 闭环脚本 m0-minillm/train.py（3.22M 参数，Mac MPS 60 秒完成 800 步训练，val_loss 4.602 → 1.046）
- docs: M0 最小闭环完成（含中/日/英三语验证），正式进入 M1（a1-basics 底座逐件手写与单测验收）

## 2026-12-30
- feat: 完成 0→1→10 全部 6 站全中文+英文专有名词互动网页（stage1-blackbox.html 至 stage6-reasoning.html）及 Mac MPS 实测脚本（BPE、KV Cache、Scaling Law、SFT+Tool Calling、GRPO RLVR）
- feat: 新增第 7 站前沿架构互动网页 stage7-modern-arch.html（RoPE / MoE / VLM 多模态）与 Mac MPS 实证脚本 stage7_modern_arch_lab.py
- feat: 新增 0→1→10 七站统一主页索引 index.html，并为全部 7 站补充顶部全站导航栏与上下站跳转
