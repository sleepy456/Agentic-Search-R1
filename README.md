# Agentic-Search-R1: Multi-Turn Search-Augmented Reasoning with GRPO

基于 **Qwen3-4B** 与 **veRL** 框架构建的轻量级多轮工具检索强化学习（Agentic RL）实践项目，重点探索可验证奖励设计（RLVR）、检索词掩码（Retrieved Token Masking）以及多轮检索策略中的 Reward Hacking 抑制。

## Project Roadmap

- [x] **Stage 0**: 仓库初始化与工程目录搭建
- [ ] **Stage 1**: 轻量级本地检索服务（BM25 / 子集语料索引）与多轮 `<search>` / `<information>` 交互闭环验证
- [ ] **Stage 2**: 基于 `Qwen3-4B` 的多跳问答数据预处理与 Baseline 零样本/SFT 评测（NQ / HotpotQA 子集）
- [ ] **Stage 3**: 基于 `veRL` 的多轮 GRPO 训练管线复现与 Retrieved Token Masking 消融
- [ ] **Stage 4**: 奖励函数改进实验（结果 EM/F1 + 结构化格式门控 + 冗余检索步数惩罚）与训练动态分析

## Directory Structure

```text
Agentic-Search-R1/
├── configs/          # veRL / GRPO 训练与评测 YAML 配置
├── scripts/          # 数据预处理、检索服务启动、训练与评测脚本
├── src/
│   ├── retriever/    # 轻量级本地检索后端与缓存封装
│   ├── rewards/      # 多目标奖励函数（EM/F1、格式校验、检索效率惩罚）
│   └── eval/         # 自动化评测与 Bad Case 统计分析
└── docs/             # 实验记录、显存/吞吐账本与消融分析报告
```

## Acknowledgements

本项目在复现与改进过程中参考了以下优秀开源工作：
- [Search-R1](https://github.com/PeterGriffinJin/Search-R1)
- [veRL](https://github.com/verl-project/verl)
