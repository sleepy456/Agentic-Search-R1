# 奖励函数设计说明：从稀疏 EM 到防作弊检索效率塑造（`src/rewards/`）

## 1. 设计背景与原版 `Search-R1` 的三个实证痛点

原版 `Search-R1`（COLM 2025, Section 3.4）仅采用二值精确字符串匹配 $r_\phi(x, y) = \text{EM}(a_{\text{pred}}, a_{\text{gold}}) \in \{0, 1\}$。在轻量级基座（3B/4B）与 GRPO 组相对优化设定下，纯二值结果奖励存在三类显著问题：

1. **组内全零方差导致早期冷启动梯度消失**：当某道多跳难题的 $G=5$ 条采样轨迹均未完全命中精确字符串（例如真值为 `San Francisco, California`，某条轨迹已检索并答出 `San Francisco`）时，二值 EM 给出 $[0, 0, 0, 0, 0]$，组内标准差 $\sigma = 0 \Rightarrow \hat{A}_{i} = 0$，整组采样无法产生有效策略梯度。
2. **重复查询死循环（见原论文附录 Table 14 & Table 16）**：原版未对检索查询施加去重约束，模型常在相邻轮次发出高度雷同甚至完全一致的 `<search>` 查询，既浪费动作预算 $B$，又引发同步批处理中的长尾木桶等待（Rollout Stragglers）。
3. **潜在标签伪造与格式混分（Reward Hacking）**：若模型自行在生成区编造 `<information>...</information>` 块，或对 `<search>` 格式赋予过高无条件奖励，策略易退化为“伪造检索”或“躺平刷格式分”。

---

## 2. 三级复合奖励公式（`compute_score_detailed`）

参考后续 `R1-Searcher`、`StepSearch` 等检索推理强化学习工作的演进思路，我们在 `src/rewards/qa_rewards.py` 中同时提供原版基线 `compute_score_em` 与三级复合奖励 `compute_score`（直接兼容 `veRL` 的 `reward.custom_reward_function` 接口）：

1. **防作弊硬门控（Hard Anti-Hacking Gate）**：
   先剥离紧跟在 `</search>` 之后的合法环境注入 `<information>` 块，仅在模型自生成文本区检测异常。若检测到**模型伪造 `<information>` 标签**或**缺失闭合 `<answer>...</answer>`**，直接返回惩罚分 **`-0.20`**（不计算任何答案分）。
2. **稠密过渡主奖励 + 微弱结构破冰分**：
   $$R_{\text{ans}} = 0.70 \cdot \text{EM}(a_{\text{pred}}, a_{\text{gold}}) + 0.30 \cdot \text{F1}_{\text{token}}(a_{\text{pred}}, a_{\text{gold}})$$
   $$R_{\text{fmt}} = \begin{cases} +0.05, & \text{若每轮均严格遵循 } \texttt{<think>} \to (\texttt{<search>}) \to \texttt{<answer>} \\ 0.0, & \text{其他已产出答案但格式不严谨情况} \end{cases}$$
3. **去重与条件化超额步数惩罚**：
   对同一轨迹内的历史查询计算归一化词集 Jaccard 相似度 $\text{Sim}(q_k, q_j) = \frac{|T(q_k)\cap T(q_j)|}{|T(q_k)\cup T(q_j)|}$：
   - **重复查询惩罚**：若 $\max_{j < k} \text{Sim}(q_k, q_j) \ge 0.80$，每发生一次重复查询扣减 $P_{\text{dup}} = 0.15$；
   - **免罚两跳预算与超额微罚**：前 `free_search_budget = 2` 次不重复查询**完全免罚**（保护单跳与两跳检索）；超出 2 次的独特查询（$u_{\text{excess}} = \max(0, N_{\text{unique}} - 2)$），若最终答错每步扣 `0.05`（抑制无效死磕），若最终答对仅微扣 `0.02`（在同对轨迹间温和偏好更精炼的检索路径）：
   $$R_{\text{total}} = \max\big(-0.20,\; R_{\text{ans}} + R_{\text{fmt}} - 0.15 \cdot N_{\text{dup}} - c_{\text{step}} \cdot u_{\text{excess}}\big)$$
