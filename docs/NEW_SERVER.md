# Ubuntu 22.04 / 单 GPU / 8 CPU 配额：安全执行清单

1. `pwd; python -V; nvidia-smi; df -h .`。以当前实际结果为准，不按 12 月 1 日环境清单判断资源。
2. 在自己的写目录解压。不要写入系统共有 conda 环境，不要杀死现有 GPU 任务。
3. 先 `bash scripts/00_cpu_smoke.sh`、`PYTHONPATH=src python -m pytest -q`，这个阶段不占 GPU。
4. `FINQA_DIR=/abs/path/FinQA/dataset bash scripts/01_prepare_finqa.sh`。拒绝率、同报告泄漏须人工查看。
5. 将模型实际路径设为 `MODEL_DIR`。`nvidia-smi` 若忙，先向调度器申请空闲时隙。不要写无穷重试脚本。
6. 模型最小 8 条 DEV 推理：`GPU_APPROVED=YES bash scripts/02_model_smoke.sh`；注意诊断参数尚不足以估计错误假设权重，不能因此推动训练。
7. 格式通过后在固定 DEV 单次推理完整集：`GPU_APPROVED=YES bash scripts/02_infer_dev.sh`。若格式或程序错误高，先报告并 STOP。
8. 按 README 执行 `02b_infer_model_hard.sh`、`02c_infer_heldout.sh`、`03_select_and_audit.sh` 和 `03_gate_a.sh`；没有独立审核文件则 STOP。仅在报告负责人审查“有真实错误、方案区分有额外空间、Token 公平”之后，执行训练脚本。

## 版本建议

- 可以优先尝试已经定位的 `unified_infer` Python 3.10 / Torch 2.8 / Transformers 4.57.6 / PEFT 0.17；不保证加载目标 Qwen3 权重。
- 使用 `current` 的 nightly Torch 可能引入兼容风险；对 sm_120 应优先使用已验证 GPU kernel 的环境。
- vLLM/Ray/verl/FlashAttention 不是本项目必需；没有理由安装或重建它们。

## 文件与日志安全

- 原始数据不得被覆盖；本仓库的输出默认在 `outputs/`，不被 Git 跟踪。
- 用新的输出目录运行同一个实验，不覆盖成功后再运行的产物。某些仅用于开发的 Smoke 目录可以显式重置。
- CPU Python 进程总并发控制在 4–6（8 CPU cgroup 配额）；单 GPU 模型一次只允许一个作业，不自动并发。
- GPU 上已存在别人的进程时，用户必须等待调度，不得强行抢占。

## 端到端准入状态

`CPU_TESTS_PASS` 只说明程序逻辑有效；
`MODEL_SMOKE_PASS` 说明目标模型可以按格式执行；
`DATA_GOLD_PASS` 说明至少一个官方数据协议可用；
`HIDE_PILOT_ADMITTED` 还必须有跨报告的错误程序辨别空间；
`METHOD_GAIN_PROVEN` 只能在同成本、跨 Seed、独立 Test 结果成立后使用。
