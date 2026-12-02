# 最小可复现交付目录与预注册决策

## CPU 必须成功的模块

- `python -m pytest -q`：数值、FinQA DSL、安全解析、公开 Gold 校验、合成程序、模型输出协议、错误程序假设权重、选样、家族泄漏、Bootstrap 以及 GPU Gate。
- `bash scripts/00_cpu_smoke.sh`：生成 demo，运行全套无模型 CPU 管线，科研 Gate 应返回 `BLOCKED`。
- `hidepilot generate-pool`：标记为 synthetic 的 10 种执行任务模板，金标准由 DSL 计算。
- `hidepilot prepare-finqa`：官方训练与 Dev 数据。Unsupported 操作按来源数原样保留在拒绝摘要。

## 实验交付内容

- `import_manifest.json`：每个官方数据 split 的输入 sha256、接受率与拒绝原因。
- `leakage.json`：训练候选池中与 Dev 同报告族剔除的样本。
- `dev_pred.jsonl`：逐条原始生成、有效性、是否截断、token 成本和数值分。
- `hypotheses.json`：被预测解释支持的程序突变类别及权重，不能解释的错误数量。
- `synthetic_train_pool.jsonl`：带可执行 Gold 的训练候选数据。
- `selection_manifest.json`：各 Arm 选择数、报告来源数、均值与 HIDE-结构难度重合度。
- `token_report.json`：真实 tokenizer Token 成本公平性；PASS 前不训练。
- `runs/*/run_manifest.json`：每个 Adapter 的 Seed、模型、训练数据 sha256、固定步数和 loss。
- `dev_hide_vs_random.json`：按报告来源 Cluster Bootstrap 的准确率差异与格式错误数。

## 单独执行许可

- `GO_INFRA`: 格式协议可用，实际模型、数据、scorer 均可用。
- `GO_HYPOTHESES`: 存在独立 report family 的正确程序与错误程序可观测区分。
- `GO_SELECTION`: HIDE 不等于结构难度、随机等强简单策略。
- `GO_TRAINING`: 人工审核已独立满足前三项，Token audit PASS，调度器允许 GPU。
- `GO_PAPER`: ≥3 Seeds、独立官方 Test、最强同预算对照、跨程序结构实验有可信增量。

此仓库实现到 GO_TRAINING 的技术门槛与训练程序，但绝不宣称已达到 GO_PAPER。
