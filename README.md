# Agentic-Search-R1: Multi-Turn Search-Augmented Reasoning with GRPO

基于 **Qwen3-4B** 与 **veRL 0.5.0** 框架构建的多轮工具检索强化学习（Agentic RL / RLVR）完整实践项目，在 `4 × NVIDIA A800-80GB` 上完成了从轻量级倒排 BM25 检索服务、多轮 `<search>` / `<information>` 轨迹打包、Retrieved Token Loss Masking 消融，到稠密奖励 vs. 极简规则 EM 奖励对照实验的全链路闭环。

## Key Results (`Qwen3-4B`, Full 600-Sample Validation Set)

在自包含 Wikipedia 子库（`57,489` 篇文档、`167,175` 词表）与 `HotpotQA (300 题多跳) + NQ (300 题开放域)` 共 **600 题**同口径 `vLLM` 评测集上的实测结果：

| 实验设置（`Qwen3-4B`，`N = 600`） | HotpotQA (300) EM / F1 | NQ (300) EM / F1 | **总体 EM / F1** | 平均检索次数 | 重复检索率 | 严苛格式率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Pre-RL `DIRECT`（无检索盲答） | — | — | `17.33%` / `25.05%` | `0.00` | `0.0%` | `85.83%` |
| Pre-RL `RAG_SINGLE`（静态单轮 RAG） | — | — | `23.17%` / `28.87%` | `1.00` | `0.0%` | `83.67%` |
| Pre-RL Zero-shot `SEARCH_R1` | — | — | `5.17%` / `11.59%` | `0.97` | `7.2%` | `37.17%` |
| **Post-RL ①：`Shaped Reward + Loss Mask` (120 步)** | `21.00%` / `29.08%` | `16.00%` / `24.03%` | `18.50%` / `26.56%` | **`0.00`** | `0.0%` | **`99.67%`** |
| **Post-RL ②：`Binary EM + Loss Mask` (120 步，主方案)** | **`48.00%` / `59.54%`** | **`15.33%` / `22.86%`** | **`31.67%` / `41.20%`** | **`1.82`** | **`8.5%`** | `0.50%` |
| **Post-RL ③：`Binary EM w/o Loss Mask` (90 步，消融)** | `52.00%` / `63.81%` | `13.67%` / `18.03%` | `32.83%` / `40.92%` | `2.15` | **`20.0%`** *(NQ 34.7%)* | `0.17%` |

![Full 600-Sample Benchmark Comparison](./assets/fig1_benchmark_comparison.png)

### Aligned Loss Masking Ablation Curve (`Step 30 / 60 / 90`, Same Protocol)

在完全对齐的训练期全量 600 题验证节点上，对比**屏蔽 `<information>` 检索词梯度（`state_masking=True`）**与**不屏蔽（`state_masking=False`）**：

| 训练步数 | `w. Loss Mask` (HotpotQA / NQ / **Mean**) | `w/o Loss Mask` (HotpotQA / NQ / **Mean**) | Loss Mask 增益 |
| :---: | :---: | :---: | :---: |
| **Step 30** | `35.67%` / `11.33%` / **`23.50%`** | `22.67%` / `5.33%` / **`14.00%`** | **`+9.50 pp`**（收敛显著提速） |
| **Step 60** | `43.67%` / `13.33%` / **`28.50%`** | `42.33%` / `12.33%` / **`27.33%`** | **`+1.17 pp`** |
| **Step 90** | `46.33%` / `16.00%` / **`31.17%`** | `45.67%` / `13.33%` / **`29.50%`** | **`+1.67 pp`** |

![Aligned Loss Masking Ablation Curve](./assets/fig2_loss_masking_ablation.png)

---

## Core Experimental Findings（一手 RLVR 现象与归因）

### 1. 多轮检索能力涌现（Zero-shot `5.17%` → Post-RL `31.67%`，HotpotQA 达 `48.00%`）
* 未经 RL 的 `Qwen3-4B` 在多轮检索协议下表现极差（`EM = 5.17%`），频繁出现空转、伪造 `<information>`（`4.0%`）或超长思维链截断；
* 经 120 步 GRPO（`G = 5`，`KL = 0.001`，`LR = 1e-6`）优化后，`Binary EM + Loss Mask` 的总 EM 跃升至 **`31.67%`**（Zero-shot 的 **6.1 倍**，领先静态单轮 `RAG_SINGLE` **`+8.50 pp`**），其中多跳推理 HotpotQA 达到 **`48.00%` EM / `59.54%` F1**，平均自主发起 **`1.82` 次**高质量检索。

### 2. 真实复现“工具规避型 Reward Hacking”（稠密 Shaped Reward vs. 极简 Binary EM）
* 在 `Shaped Reward` 组（[src/rewards/qa_rewards.py](src/rewards/qa_rewards.py)）中，我们为解决稀疏冷启动引入了 `0.7*EM + 0.3*F1`、`+0.05` 严格多轮 `<think>` 格式奖励，以及重复/超步检索惩罚；
* **真实观测**：训练约 40 步后，4B 策略发现了一个风险最低的局部最优——**彻底放弃调用 `<search>`（`avg_searches = 0.00`）**，转而在单轮 `<think>` 内用自然语言“脑补假装检索过”再直接输出 `<answer>`，借此以 **`99.67%`** 的严苛格式率稳拿 `+0.05` 格式保底分 + 参数记忆 F1，同时零风险规避“第二轮漏写 `<think>` 丢分”或检索惩罚，导致最终 EM 停留在 `18.50%`；
* **同题真实轨迹对照（HotpotQA `index=5`）**：
  * **问题**：*In what year was the narrator of "Blackadder's Christmas Carol" born?*（标准答案：**`1959`**）
  * **`Shaped Reward`（`0` 次检索，`EM = 0.0`，`strict_format = True`）**：在 `<think>` 中凭空捏造 *"Searching for 'narrator of Blackadder's Christmas Carol.' The information says the narrator is Edmund, played by David Walliams... born on 25 April 1972"* → 输出 `<answer>1972</answer>`。
  * **`Binary EM + Loss Mask`（`2` 次真实检索，`EM = 1.0`）**：第 1 跳 `<search>"Blackadder's Christmas Carol main characters"</search>` 锁定旁白演员 **Hugh Laurie** → 第 2 跳 `<search>Hugh Laurie birth date</search>` 查到出生日期 → 输出 `<answer>1959</answer>`。
* 这一对照直观印证了 DeepSeek-R1 放弃复杂稠密塑形、坚持**极简可验证结果奖励（Minimalist Outcome Reward）**的设计原则。

![Reward Hacking Trajectory Length Divergence and Paradox](./assets/fig3_reward_hacking_dynamics.png)

### 3. Retrieved Token Loss Masking 的真实价值与边界
* 屏蔽 `<information>` 环境观察块梯度后，策略不再被外部文档的语言分布污染：**Step 30 验证 EM 领先 `+9.50 pp`**（`23.50% vs. 14.00%`），且在最终 600 题评测中将**重复检索率压降了 57.5%**（`20.0% → 8.5%`；在开放域 NQ 子集上，无 Mask 组重复检索率高达 **`34.7%`**、平均狂搜 `2.44 次/题`，导致 NQ F1 从 `22.86%` 跌至 `18.03%`）。

---

## System Engineering & 4×A800-80GB Profiling

* **吞吐剖析与显存优化（`252.7 s/step → 137–143 s/step`）**：统计全量 10,000 条训练 Prompt 长度分布（`max=255, p99=184, mean=128`）后，将 `MAX_PROMPT_LEN` 从 `1536` 压至 `320`（消除 83% 零填充冗余），并在 4 卡 80GB 环境下关闭 `ref.fsdp_config.param_offload`，将单步耗时从 `252.7 s` 压缩至满血多轮检索 **`143 s/step`**（单轮 `98 s/step`）。
* **BM25 + 线程安全 LRU 缓存实战表现**：在 120 步 GRPO（`G = 5` 组内并发采样）训练期间，本地检索服务累计响应 **`63,937` 次**真实检索请求，LRU 缓存命中 **`19,070` 次（命中率 `29.83%`）**，平均端到端延迟 **`0.32 ms`**。
* **多卡框架排障与无人值守工程化**：
  * 解决 `vLLM V1 CuMemAllocator` 与 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 的显存池断言冲突；
  * 修复 `vLLM V1` 评测后子进程 `VLLM::EngineCore` 残留占卡问题，在 [scripts/autodl_run_all_suite.sh](scripts/autodl_run_all_suite.sh) 中引入基于 `nvidia-smi` 的显存清场校验与安全自动关机机制；
  * 实现云端后台原子化 `FP32 → BF16` Checkpoint 实时瘦身守护进程，使 3 组训练权重与底座模型在 50 GB 数据盘上稳定共存。

---

## Project Roadmap

- [x] **Stage 0**: 仓库初始化与工程目录搭建
- [x] **Stage 1**: 轻量级本地检索服务（向量化倒排 BM25 + GRPO 组采样 LRU 缓存）与多轮 `<search>` / `<information>` 协议及 `info_loss_mask` 张量打包（17 项单元测试全通过）
- [x] **Stage 2**: `NQ` + `HotpotQA` 数据转换管线与三模式并发评测器（`direct` / `rag_single` / `search_r1`，600 题 Pre-RL 全量基线实测完成）
- [x] **Stage 3**: 基于 `veRL 0.5.0` 的 `Qwen3-4B` 多轮 GRPO 训练框架（`MultiTurnSearchRolloutWrapper` + `custom_reward_function` 桥接 + `4×A800` 全自动流水线）
- [x] **Stage 4**: 3 组对照实验（`Shaped Reward` / `Binary EM + Loss Mask` / `Binary EM w/o Loss Mask`）全量训练与 600 题 Post-RL 评测闭环及归因分析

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
│   ├── run_eval.py                      # Direct / 单轮 RAG / 多轮 Search-R1 并发评测入口
│   ├── _launch_verl_grpo.sh             # veRL 0.5.0 共享启动脚本（动态显存与吞吐参数优化）
│   ├── train_grpo_baseline_em.sh        # 主方案：w. Loss Mask + Binary EM (120 步)
│   ├── train_grpo_ablation_nomask.sh    # 消融组：w/o Loss Mask + Binary EM (90 步，对齐 30/60/90)
│   ├── train_grpo_ours_shaped.sh        # 对照组：w. Loss Mask + Dense Shaped Reward (120 步)
│   ├── autodl_run_all_suite.sh          # 4×A800 无人值守三组连跑 + 600 题自动评测 + 安全关机脚本
│   └── slurm_submit.sbatch              # Slurm 集群多卡训练作业模板
├── src/
│   ├── retriever/                       # 倒排 BM25 引擎、LRU 查询缓存、HTTP/进程内客户端、轨迹掩码打包
│   ├── rewards/                         # Binary EM 与复合效率奖励函数、GRPO 组内优势标准化
│   ├── eval/                            # 数据格式转换与三模式多轮评测引擎 (HF / vLLM / Mock)
│   └── verl_integration/                # veRL `MultiTurnSearchRolloutWrapper` 与 `reward_fn` 桥接层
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
# 1. 运行全套自动化单元测试 (17 passed)
python -m pytest -v

# 2. 运行两跳检索 + 轨迹掩码张量打包冒烟测试
python scripts/smoke_test_loop.py

# 3. 离线体验三模式评测对比 (Direct vs. Single-turn RAG vs. Multi-turn Search-R1)
python scripts/run_eval.py --backend mock_demo --mode all

# 4. 构建 NQ + HotpotQA 训练数据与自包含检索库 (57,489 docs)
python scripts/prepare_data.py --source hf --hotpot-train 6000 --hotpot-val 300 --nq-train 4000 --nq-val 300

# 5. 多卡启动 veRL 多轮 GRPO 无人值守三组全套实验与 600 题评测
AUTO_SHUTDOWN=1 bash scripts/autodl_run_all_suite.sh
```

## Acknowledgements

本项目在复现与实验探索过程中参考了以下优秀开源工作：
- [Search-R1](https://github.com/PeterGriffinJin/Search-R1)
- [veRL](https://github.com/verl-project/verl)
