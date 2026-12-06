# Agentic-Search-R1: Multi-Turn Search-Augmented Reasoning with GRPO

基于 **Qwen3-4B** 与 **veRL** 框架构建的轻量级多轮工具检索强化学习（Agentic RL）实践项目，重点探索可验证奖励设计（RLVR）、检索词损失掩码（Retrieved Token Loss Masking）以及多轮检索策略中的 Reward Hacking 抑制与查询去重优化。

## Project Roadmap

- [x] **Stage 0**: 仓库初始化与工程目录搭建
- [x] **Stage 1**: 轻量级本地检索服务（向量化倒排 BM25 + GRPO 组采样 LRU 缓存）与多轮 `<search>` / `<information>` 协议及 `info_loss_mask` 张量打包闭环验证
- [x] **Stage 2**: 多跳问答数据转换管线（`NQ` + `HotpotQA` -> `veRL` Parquet & 自包含 Wikipedia 检索子库）与三模式评测器（`direct` / `rag_single` / `search_r1`，支持单卡 `RTX 3090` 零成本评测；待跑全量 GPU 基线数值）
- [x] **Stage 3**: 基于 `veRL` 的 `Qwen3-4B` 多轮 GRPO 训练配置、自定义奖励桥接层（`src/verl_integration/`）及 AutoDL / Slurm 多卡实验启动脚本（含 `state_masking` 消融；待跑多卡训练曲线）
- [x] **Stage 4**: 复合效率奖励函数（`src/rewards/qa_rewards.py`：`0.7 EM + 0.3 F1` 稠密冷启动过渡 + 防伪造 `<information>` 门控 + `Jaccard >= 0.80` 重复查询惩罚 + 2 跳免费预算；待上卡完成消融对比）

## Directory Structure

```text
Agentic-Search-R1/
├── configs/
│   └── qwen3_4b_grpo_search.yaml        # Qwen3-4B + veRL 多轮 GRPO 核心超参配置
├── data/
│   ├── sample_corpus.jsonl              # 多跳问答 + 近似词干扰项轻量验证语料
│   └── sample_qa.jsonl                  # 1-hop / 2-hop 离线闭环验证问答集
├── scripts/
│   ├── serve_retriever.py               # 启动兼容 Search-R1 `/retrieve` 协议的本地检索 HTTP 服务
│   ├── smoke_test_loop.py               # 多跳交互 + GRPO 组缓存 + info_loss_mask 冒烟测试
│   ├── prepare_data.py                  # NQ / HotpotQA -> veRL Parquet & BM25 语料一键构建
│   ├── run_eval.py                      # Direct / 单轮 RAG / 多轮 Search-R1 自动化评测入口
│   ├── train_grpo_baseline_em.sh        # 实验 1：Search-R1 标准复现 (w. Mask + Binary EM)
│   ├── train_grpo_ablation_nomask.sh    # 实验 2：检索词掩码消融 (w.o. Mask + Binary EM)
│   ├── train_grpo_ours_shaped.sh        # 实验 3：复合防刷分与去重效率奖励 (w. Mask + Shaped Reward)
│   └── slurm_submit.sbatch              # Slurm 集群节点内检索服务伴随启动与多卡训练作业模板
├── src/
│   ├── retriever/                       # 倒排 BM25 引擎、LRU 查询缓存、HTTP/进程内客户端、轨迹掩码打包
│   ├── rewards/                         # Baseline EM 与三元复合奖励函数、GRPO 组内优势标准化
│   ├── eval/                            # 数据格式转换与三模式多轮评测引擎 (HF / vLLM / Mock)
│   └── verl_integration/                # veRL `custom_reward_function` 无侵入接入桥接层
├── tests/
│   ├── test_stage1_retriever.py
│   ├── test_rewards.py
│   └── test_stage2_and_stage3.py
└── docs/
    ├── stage1_architecture_notes.md
    ├── stage2_3_training_and_eval.md
    └── reward_design_notes.md
```

## Quickstart

```bash
# 1. 运行全套自动化单元测试 (Stage 1 - Stage 4)
python -m pytest -v

# 2. 运行两跳检索 + 轨迹掩码张量打包冒烟测试
python scripts/smoke_test_loop.py

# 3. 离线体验三模式评测对比 (Direct vs. Single-turn RAG vs. Multi-turn Search-R1)
python scripts/run_eval.py --backend mock_demo --mode all

# 4. 在 GPU 服务器上构建 NQ + HotpotQA 训练数据与自包含检索库
python scripts/prepare_data.py --source hf --hotpot-train 6000 --hotpot-val 500 --nq-train 4000 --nq-val 500

# 5. 单卡 RTX 3090 跑 Qwen3-4B 训练前零样本评测基线
python scripts/run_eval.py --backend hf --model Qwen/Qwen3-4B \
    --dataset data/processed/val.parquet --corpus data/processed/wiki_subcorpus.jsonl --mode all

# 6. 多卡启动 veRL 多轮 GRPO 训练（或通过 `sbatch scripts/slurm_submit.sbatch` 提交）
python scripts/serve_retriever.py --corpus data/processed/wiki_subcorpus.jsonl --port 8000 &
bash scripts/train_grpo_ours_shaped.sh
```

## Acknowledgements

本项目在复现与改进过程中参考了以下优秀开源工作：
- [Search-R1](https://github.com/PeterGriffinJin/Search-R1)
- [veRL](https://github.com/verl-project/verl)
