# KKT_LLM

[English](README.md) · [算法原理](docs/METHOD_ZH.md) · [复现实验](docs/REPRODUCING.md)

我们让 Qwen3-0.6B 在严格凸二次规划中选择要加入或移除的约束。每次修改工作集后，数值求解器重新计算候选解和乘子。模型最多可以做 20 次决策，其中包括最后的 `STOP`。停止时，四项归一化 KKT 残差都不超过 `1e-5` 才算成功。

## 复现结果表

在仓库根目录用 Python 3.11 或更高版本运行下面的命令。脚本用标准库读取[逐条评估记录](reference/step_reward_20261117/evaluation)，检查题目和推理种子，然后计算成功率和残差面积。

```bash
python scripts/results.py
```

| 方法 | ID 成功率 | OOD 成功率 | ID 残差面积 | OOD 残差面积 |
|---|---:|---:|---:|---:|
| SFT | 82.81% | 84.38% | 0.2795 | 0.2515 |
| GRPO | 86.72% | 87.50% | 0.2478 | 0.2349 |
| Credit | 86.33% | 92.19% | 0.2482 | 0.2129 |
| Process | 88.67% | 92.97% | 0.2405 | 0.2131 |
| Greedy | 92.97% | 97.66% | 0.2288 | 0.1993 |

分布内（ID）和分布外（OOD）各有 128 道题。每个学习策略用推理种子 11 和 22 各跑一遍，Greedy 每题跑一次。所有方法都从空工作集出发。残差面积是 20 步内归一化误差代价的平均值，越小表示求解过程中偏离最优条件的程度总体越低。

在 256 次 OOD 测试中，Credit 比 GRPO 多成功 12 次，Process 比 Credit 多成功 2 次。后一组差异的[配对置信区间](reference/step_reward_20261117/REPORT.txt)包含零。每种模型只训练了一次。

## 方法

假设两次尝试先加入同一条约束。第一次在满足最优条件后停止，第二次又删除这条约束，最终失败。两次相同的初始操作应该得到相反的反馈吗？

- **SFT** 模仿知道最优工作集的教师。
- **GRPO** 给同一条轨迹中的每个动作相同的优势值。
- **Credit** 保持 GRPO 的总奖励，在相同状态下比较后续累计奖励。没有其他轨迹经过的状态，优势值为零。
- **Process** 在 Credit 的基础上，从总奖励中扣除残差面积的 0.1 倍。
- **Greedy** 根据乘子和约束违反程度来选行。一次决策中可以试解多个线性系统。

读代码时可以从[工作集更新](kkt_agent/active_set_env.py)和 [KKT 检验](kkt_agent/kkt_verifier.py)开始，接着看[逐步奖励](kkt_agent/step_rewards.py)和[策略更新](kkt_agent/grpo.py)。

## 运行实验

在新的 Python 环境中运行 CPU 示例和测试。

```bash
python -m pip install -e '.[dev]'
bash scripts/run.sh examples/active_set_demo.py
bash scripts/reproduce.sh cpu
bash scripts/run.sh scripts/audit_step_reward_reference.py
```

从头训练需要 CUDA GPU。建议使用全新的工作目录。已有数据和 SFT 权重时，可按照[复现指南](docs/REPRODUCING.md)跳过相应步骤。

```bash
python -m pip install -e '.[train,analysis,dev]'
bash scripts/reproduce.sh data
bash scripts/reproduce.sh sft
bash scripts/reproduce.sh posttrain results/seed42
python scripts/results.py --root results/seed42
```

训练集有 5,000 道题，每题 12 个变量和 30 至 40 条不等式约束。教师给出 54,307 次决策，前 12,000 次构成 SFT 样本池。SFT 更新 200 次，每次用 4 个样本。GRPO、Credit 和 Process 从同一个秩为 8 的 LoRA 适配器独立开始训练，种子为 42，均更新 200 次，每次采样 4 条轨迹。OOD 测试集包括 64 道条件数为 10,000 的题和 64 道变量维数为 16 的题。

[全量测试](reference/results/comparison.csv)使用 1,000 道 ID 题和 3 个推理种子，SFT 和 GRPO-B 的 ID 成功率分别为 78.57% 和 85.10%。[组大小实验](reference/final_group8_20261205/INDEX.md)的评估记录单独保存。
