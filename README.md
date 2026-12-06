# Agentic-Search-R1: Multi-Turn Search-Augmented Reasoning with GRPO

基于 **Qwen3-4B** 与 **veRL** 框架构建的轻量级多轮工具检索强化学习（Agentic RL）实践项目，重点探索可验证奖励设计（RLVR）、检索词掩码（Retrieved Token Masking）以及多轮检索策略中的 Reward Hacking 抑制。

## Project Roadmap

- [x] **Stage 0**: 仓库初始化与工程目录搭建
- [x] **Stage 1**: 轻量级本地检索服务（向量化倒排 BM25 + 组采样 LRU 缓存）与多轮 `<search>` / `<information>` 协议及 `info_loss_mask` 张量打包闭环验证
- [ ] **Stage 2**: 基于 `Qwen3-4B` 的多跳问答数据预处理与 Baseline 零样本/SFT 评测（NQ / HotpotQA 子集）
- [ ] **Stage 3**: 基于 `veRL` 的多轮 GRPO 训练管线复现与 Retrieved Token Masking 消融
- [ ] **Stage 4**: 奖励函数改进实验（代码已就绪：`src/rewards/qa_rewards.py` 实现 `0.7 EM + 0.3 F1` + 防伪造 `<information>` 门控 + Jaccard 重复查询惩罚；待上卡完成消融训练对比）

## Directory Structure

```text
Agentic-Search-R1/
├── configs/                  # veRL / GRPO 训练与评测 YAML 配置
├── data/
│   └── sample_corpus.jsonl   # 多跳问答 + 近似词干扰项轻量验证语料（兼容 Search-R1 格式）
├── scripts/
│   ├── serve_retriever.py    # 启动兼容 Search-R1 `/retrieve` 协议的本地检索 HTTP 服务
│   └── smoke_test_loop.py    # 多跳交互 + GRPO 组缓存 + Retrieved Token Masking 冒烟测试
├── src/
│   ├── retriever/            # 倒排 BM25 引擎、LRU 查询缓存、HTTP/进程内客户端、轨迹掩码打包
│   ├── rewards/              # 多目标奖励函数（EM/F1、格式校验、检索效率惩罚）
│   └── eval/                 # 自动化评测与 Bad Case 统计分析
├── tests/
│   ├── test_stage1_retriever.py
│   └── test_rewards.py
└── docs/
    ├── stage1_architecture_notes.md
    └── reward_design_notes.md
```

## Quickstart (Stage 1 Verification)

```bash
# 1. 运行自动化单元测试
python -m pytest -v

# 2. 运行两跳检索 + 轨迹掩码张量打包冒烟测试
python scripts/smoke_test_loop.py

# 3. 独立启动兼容 Search-R1 的 `/retrieve` HTTP 服务
python scripts/serve_retriever.py --corpus data/sample_corpus.jsonl --host 127.0.0.1 --port 8000 --topk 3
```

## Acknowledgements

本项目在复现与改进过程中参考了以下优秀开源工作：
- [Search-R1](https://github.com/PeterGriffinJin/Search-R1)
- [veRL](https://github.com/verl-project/verl)
