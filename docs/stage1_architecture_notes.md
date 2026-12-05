# Stage 1 设计说明：轻量检索后端与多轮状态掩码（Retrieved Token Masking）

## 1. 为什么先做轻量倒排 BM25 + LRU 缓存？

原版 `Search-R1` 默认加载完整 Wikipedia-18（约 2100 万段落、60GB+ FAISS 索引）或依赖 `Pyserini`（强依赖特定版本 JDK/JVM）。在高校共享计算节点（无 root 权限）或单卡租用环境中，环境拉起与磁盘 I/O 开销极高。

`src/retriever/bm25_engine.py` 采用纯 Python + `NumPy` 稀疏倒排表实现标准 **Okapi BM25**（Robertson 平滑 IDF，$k_1=1.5, b=0.75$）：
- **接口 100% 对齐 `Search-R1`**：`POST /retrieve` 接收 `{"queries": [...], "topk": k, "return_scores": bool}`，返回 `{"result": [[{"document": {"id", "title", "contents"}, "score": ...}]]}`，训练阶段可无缝切换至全量 E5/FAISS 检索服务而无需改动 Rollout 代码。
- **面向 GRPO 组采样的线程安全 LRU 缓存**：在 GRPO 中，同一条 Prompt 会并发采样 $G$ 条轨迹（如 $G=5 \sim 8$），第一跳生成的 `<search>` 查询高度重合。通过归一化查询键 `(norm_query, topk)` 命中内存 LRU 缓存，避免重复词项打分与检索尾延迟抖动。

## 2. 多轮交互数据流与张量维度（Tensor Shapes）

对于批大小 $B$、最大左填充 Prompt 长度 $P$、最大右填充多轮响应总长度 $R$，单条轨迹在交互阶段的序列由**策略生成片段**（`<think>...`, `<search>...`, `<answer>...`）与**环境注入片段**（`\n\n<information>Doc 1...</information>\n\n`）交替拼接而成：

| 张量名称 | 维度 (Shape) | Padding 方向 | 取值含义 |
| :--- | :--- | :--- | :--- |
| `input_ids` | `[B, P + R]` | Prompt 左填充 + Response 右填充 | 完整上下文 Token ID，确保所有样本在第 `P` 列对齐响应起点 |
| `attention_mask` | `[B, P + R]` | 同上 | 有效 Token 为 `1`（含 `<information>`，模型前向推理时必须可见），Pad 为 `0` |
| `response_ids` | `[B, R]` | 右填充 | 截取自 `input_ids[:, P:]` 的多轮交互区 Token ID |
| `response_mask` | `[B, R]` | 右填充 | 所有非 Pad 响应区 Token 均为 `1`（用于不做检索词掩码的消融组） |
| `info_loss_mask` | `[B, R]` | 右填充 | **仅策略模型自生成 Token 为 `1`**；环境注入的 `<information>` 片段与 Pad 强制置 `0` |

## 3. Retrieved Token Masking 的核心作用

检索返回的 `<information>` 文本由外部搜索引擎决定，并非策略网络 $\pi_\theta$ 的动作采样输出（即 $a_t \notin \pi_\theta(\cdot | s_t)$）。若在计算 GRPO 策略梯度与 $\text{KL}(\pi_\theta \| \pi_{\text{ref}})$ 时未将其置零（即直接使用 `response_mask` 而非 `info_loss_mask`）：
1. 优势信号 $\hat{A}_i$ 会错误地对外部客观文档 Token 做似然放大或抑制（训练模型去“背诵”或“排斥”搜索结果文本）；
2. 在两跳问答冒烟测试中，单条轨迹响应区共 `232` 个有效 Token，其中环境 `<information>` 占 `167` 个（占比 `72.0%`），策略真实动作仅 `65` 个 Token——不加掩码会导致超过 70% 的梯度被非策略 Token 污染。
