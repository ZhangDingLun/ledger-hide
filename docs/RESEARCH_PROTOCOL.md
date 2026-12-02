# HIDE 科研协议（不能随意后验修改）

## A. 研究主张

**H0**：与简单随机/结构复杂度/基线错误选择相比，假设区分评分并未给未见真实财务任务提供额外增益。

**H1**：在同生成候选池、同训练 Gold 信息、同训练 Token/步数和相同未见测试集合上，假设区分选样比最强简单方法改善可迁移的公式/操作规则选择。

核心独立单位：真实报告/程序家族，不是输入样本或批次调用次数。源码中 `family` 只是报告近似分组；更严谨的报告/公司/程序 OOD 需要通过独立语料来源核验。

## B. 已知方法重叠（Novelty 限制）

- 程序候选区分/CEGIS、version-space elimination、information-gain test design 是旧技术。
- R-QUEST 研究自生成题有效性与新颖性；SynCo 研究 solver-aligned 合成经验；E2L 研究 gradient-aligned experience selection；FinEvo 已开展金融自进化。
- 因此本项目**不能**声称首次做金融自生成、首次做错误程序分析、首次用信息增益选题。
- 当前 HIDE 只是一个机制 Pilot：真正的新贡献要求样本区分性与真实训练迁移存在不可由简单基线解释的耦合收益。

## C. 三项关键科学漏洞

1. **模型假设不可观测**：将预测数值匹配到某 mutant output 只能说明“与该假设兼容”，不能证明模型内部实际执行了该程序。代码明确输出 `LOW_ERROR_SUPPORT`。
2. **候选熵可能全部相似**：区分分数有最大值/最小值与重复选择报告，缺少差异直接 STOP，不能为了正结果频繁增加生成模板。
3. **合成数据转移失败**：如果 HIDE 在构造题上提高准确率但官方原始 DEV/Test 无收益，STOP。这是方法必要性的直接否证。

## D. 固定比较协议

- 标准冻结输入：原始 FinQA `train.json` + `dev.json`，必要时另一个可信执行语料。
- 当前 `original_financial` 只保留可执行且与官方 `exe_ans` 相符的 FinQA 子集。**子集不是整个 FinQA 的代表性随机样本**，报告覆盖率与拒绝原因。
- Synthetic Pool：10 个预声明模板；全部来自相同 generator 与 seed；禁止选样后为某个 Arm 额外改写题目。
- Random/Structural Hard/Model Hard/G5 Disagreement/G5 Weakness/HIDE 同池、同 `k`、同监督 Gold 信息、同初始化、同随机种子、同优化器步数。HIDE额外的 DEV 诊断成本要计入方法完整预算。
- 原始模型数字答案逐条保留；格式失败/截断不自动计为计算错误。
- 先用 DEV 选择方法，明确 DEV 不再是 Test；最终 Test 只在模型/阈值冻结后一次性运行。
- 至少 3 seed 结果与聚类误差，另需经过可复现的真实强基线；否则仅有初步 Pilot 证据。

## E. STOP 规则

- 服务器 GPU 无空闲/权限 → `GPU_RESOURCE_BLOCKED`。
- 官方程序子集极少或证据不一致 → `OFFICIAL_GOLD_BLOCKED`。
- 有效输出比例小于 95% → `OUTPUT_PROTOCOL_BLOCKED`。
- 不足 15 条有突变程序支持的 Dev 错误，或不足 3 个独立报告族 → `LOW_ERROR_SUPPORT`。
- HIDE 候选得分基本无差异、与困难度完全共线 → `NO_SELECTION_MECHANISM`。
- Token Budget 无法匹配 → `BLOCKED_TOKEN_MISMATCH`。
- 同成本强简单基线无劣势、跨 seed 无稳健收益 → `NO_INCREMENTAL_TRAINING_VALUE`。

## F. 不可夸大的事项

当前程序只实现选择**可执行的训练经验**的第一轮；未实现真正多轮 Solver—Generator 权重自进化。这是人为控制成本的机制实验，而不是完整 RSI 框架。只有最小实验真的通过后，才值得做跨轮自演化。

## G. 数值口径额外说明

- FinQA 官方程序执行评价对数值与百分数的解释不同于任意自由文本评测。本项目对 `%` 统一换算成比例（`25% = 0.25`）。
- `validate_program` 容许官方 `exe_ans` 四舍五入产生的较小误差；它是**导入筛选器**，不是最终预测准确率。
- `compare`/`inference` 用 1% 相对误差计算**直接数值答案代理准确率**，不是官方 Program ExecAcc。
- 如需原论文 ExecAcc，必须输出可执行预测 `program` 并调用官方 FinQA `evaluate.py`；未实现的指标不能在论文中报告为已复现。
