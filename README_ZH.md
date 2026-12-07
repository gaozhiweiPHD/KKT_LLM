# KKT_LLM：利用可验证的数学反馈训练优化决策 Agent

[English](README.md) · [复现步骤](docs/REPRODUCING.md) · [完整数学说明](docs/METHOD_ZH.md) · [原始研究报告](reference/report/research_report.md) · [Credit / Process 实验记录](reference/step_reward_20261117/INDEX.md)

本项目研究：**能否通过 KKT 最优性反馈，让语言模型学会更好的多轮活跃集修复决策？**

我们将任务拆成三个明确的部分：

1. **Qwen3-0.6B + LoRA 决策**：根据违反约束、活跃乘子和残差，输出 `ADD(i)`、`DROP(i)` 或 `STOP`。
2. **数值模块计算**：给定活跃约束集，求解等式约束子问题，得到候选解和乘子。
3. **独立 KKT 验证与奖励**：检查 stationarity、primal feasibility、dual feasibility、complementarity，反馈给模型；只有主动 STOP 且四项归一化残差都不超过 1e-5 才算成功。

训练先用 oracle 教师轨迹做 SFT，再从同一道题、同一个初始活跃集采样 4 条完整轨迹，通过 GRPO 更新真实 LoRA 参数。奖励分为 A（成功奖励）、B（A + 残差改善）、C（B − 动作和非法动作成本）。Oracle 只参与离线数据/教师/curriculum 构造，在线策略不读取最优解或目标活跃集。

## SFT、GRPO、Credit 和 Process Reward 的整体关系

**SFT 是共同起点，后面的各个强化学习方案分别从同一个 SFT adapter 独立训练。** 它们不是把模型依次经过 GRPO → Credit → Process 的串行训练。三组新实验共享模型、环境、验证器和训练题目序列，通过对照区分“如何分配优势”和“优化什么目标”。

```mermaid
flowchart LR
    D[离线 oracle 教师动作] --> S[SFT]
    S --> B[GRPO-B：整条轨迹优势]
    S --> C[Credit：同状态逐动作优势]
    S --> P[Process：Credit 加残差面积目标]
    B --> E[相同冷启动测试与独立 KKT 验证]
    C --> E
    P --> E
```

| 方法 | 学习目标 | 信号分配方式 | 主要代码 |
|---|---|---|---|
| SFT | 模仿离线教师动作 | action / EOS token 的交叉熵 | `scripts/train_sft.py` |
| 原始 GRPO A/B/C | 成功、端点残差改善、动作成本的不同组合 | 每条轨迹一个组相对 advantage，广播给所有动作 token | `scripts/train_grpo.py` |
| 新实验 `baseline` | 原始奖励 B | 整轨迹 advantage | `scripts/train_step_reward_ablation.py --arm baseline` |
| `credit` | 总回报严格保持 B | 同状态的未来回报比较，得到逐动作 advantage | `scripts/train_step_reward_ablation.py --arm credit` |
| `process` | B 减去固定 horizon 内的残差面积 | 在修改后的逐步奖励上使用相同 credit 估计器 | `scripts/train_step_reward_ablation.py --arm process` |

### 1. SFT：先学习动作格式与修复策略

离线 oracle 教师生成状态—动作样本，Qwen3-0.6B 通过 completion-only SFT 学习 `ADD(i)`、`DROP(i)`、`STOP` 及 EOS。数值观测只作为输入，不是要预测的标签。LoRA 作用于 q/k/v/o projection，rank=8、alpha=16；原始实验读取前 12,000 个教师状态，训练 200 个 optimizer steps。

Oracle 也用于离线构建训练课程的初始活跃集；在线模型、reward、advantage 不读取最优解或目标活跃集。正式评估始终从空活跃集开始，因此需要区分训练课程和测试条件。

### 2. 原始 GRPO：按整条轨迹的结果分配优势

同一道 QP、同一初始状态采样 $G=4$ 条完整轨迹。对每条轨迹的总奖励 $R_g$ 做组内标准化：

$$A_g=\frac{R_g-\operatorname{mean}(R)}{\operatorname{std}_{pop}(R)+10^{-4}}.$$

该轨迹所有动作 token 共用这个 $A_g$。令 $V_t$ 为四项归一化 KKT 残差之和，$S$ 为“主动 STOP 且验证通过”的指示量：

$$R_A=S,$$
$$R_B=S+0.5\,\operatorname{clip}\!\left(\log(1+V_0)-\log(1+V_T),-1,1\right),$$
$$R_C=R_B-0.01\,N_{actions}-0.05\,N_{invalid}.$$

A/B/C 改变的是总奖励，优势的分配方式相同。B 只看起点、终点与成功状态，因此同起点、同终点的不同过程可能得到相同奖励。

### 3. Credit：保持 B 的总回报，改变每一步的优势分配

这里实现的是 **same-state Monte Carlo credit assignment（同状态蒙特卡洛信用分配）**。不额外训练 critic，也不从每个状态展开额外反事实分支。

首先对 B 做有符号的逐步分解。对于第 $t$ 个动作：

$$\Phi_t=\log(1+V_t),\qquad d_t=0.5(\Phi_{t-1}-\Phi_t),$$

$$r_t^{credit}=d_t+\mathbf{1}_{t=T}\left(R_B-\sum_{j=1}^{T}d_j\right).$$

所以 $\sum_t r_t^{credit}=R_B$ **严格成立**。末步补偿包含成功奖励及原始全局裁剪的修正。有改善就有正差分，变坏就有负差分；不逐步裁掉负值，避免通过来回震荡积累虚假的正奖励。若 merit 历史出现非有限值，则把 B 全部放在末步。

接着计算无折扣的未来回报 $G_{g,t}=\sum_{j=t}^{T_g}r_{g,j}^{credit}$。只比较同一采样组里、到达**相同动作前状态**的样本：

$$A_{g,t}=\frac{G_{g,t}-\operatorname{mean}_{(i,j)\in\mathcal C(s)}G_{i,j}}
{\operatorname{std}_{pop,(i,j)\in\mathcal C(s)}G_{i,j}+10^{-4}}.$$

“相同状态”包括 QP ID、active set、当前步数、horizon、容差、上一步错误，以及全部活跃集访问次数。只匹配 active set 或步数会混淆剩余预算与循环终止条件。这个完整状态用于估计器分组，不代表把 oracle 或额外几何信息加入模型输入。

只有一个样本的状态，其 advantage 为 **0**；同状态的未来回报完全相同，也得到 0。一个动作的所有 token 共用该动作的 advantage，而不同动作可以不同。共同起点的优势等于原始 B 的优势；中间状态可能缺少可比较样本，这是当前方法的重要限制。

因此，单纯把奖励拆成逐步差分没有增加新的总目标信息；Credit 的关键是**比较哪些未来回报，以及把优势分配给哪些动作**。实现见 [`step_rewards.py`](kkt_agent/step_rewards.py) 中的 `state_key`、`returns_to_go`、`matched_advantages`。

### 4. Process Reward：增加对整个收敛过程的偏好

这里的 **Process Reward 直接由数值 KKT 验证器计算**，不是另行训练的语言模型 PRM。在 Credit 的基础上，对较大残差持续存在的时间施加成本。

令 $\rho_t$ 为动作后四项归一化残差的最大值，$\tau=10^{-5}$。验证通过时 $c_t=0$；残差非法或非有限时 $c_t=1$；其他情况：

$$c_t=\operatorname{clip}\!\left(\frac{\log(1+\rho_t/\tau)}{\log(1+1/\tau)},0,1\right).$$

用课程设定的完整 horizon $H$ 计算平均残差成本，而不是用实际停止长度 $T$：

$$\mathrm{Area}=\frac{\sum_{t=1}^{T}c_t+(H-T)c_{tail}}{H},\qquad
R_{process}=R_B-\eta\,\mathrm{Area},\quad\eta=0.1.$$

成功 STOP 后补零；失败提前终止后，按末态成本 $c_T$ 补到 $H$。这样不能靠提前失败逃避后续成本。数值候选通过验证可以有零残差成本，但仍需主动 STOP 才有成功奖励。

实现中，每步减去 $\eta c_t/H$，补齐 horizon 的尾部成本统一记在最后一步，然后继续使用与 Credit 相同的同状态 advantage。`baseline → credit` 的对照检验优势分配；`credit → process` 的对照检验增加路径目标的作用。

**Process Reward 不等于 C 的步数惩罚。** [保存的实例](reference/step_reward_20261117/matched_length_path_example.json) 中，两条轨迹都是五步成功、B 都是 1.0032424，但残差面积分别为 0.06762 和 0.12044；过程目标偏好较早降低残差的路径。$\eta=0.1$ 只把总回报中的惩罚限制在 [0, 0.1]，不意味着组内标准化后的梯度贡献只占 10%。

### 5. 三组共享哪些训练设置

三组均从同一 `checkpoints/sft/final` 出发：训练 seed=42，每组 200 次更新、每次 4 条轨迹，任务及顺序一致；前 40 次 horizon=4，中间 60 次 horizon=12，最后 100 次 horizon=20。学习率 1e-5、temperature=0.7、每个动作最多生成 12 个 token。

GRPO 更新先在每条轨迹内对生成 token 求平均，再对轨迹求平均。每组只做一次 on-policy 更新，clip epsilon=0.2、KL 系数=0。实现使用 detach 的 replay 概率作分母，初始 ratio 精确为 1，但分子保留梯度；标量 loss 接近零不等于没有学习。数值观测 token 不参与策略 loss。实现见 [`grpo.py`](kkt_agent/grpo.py)。

## Credit / Process 的新增三组对照结果

2026-11-17 的匹配实验：128 道 ID + 128 道 OOD，推理种子 11/22、batch=32、冷启动、最多 20 个动作；每个 LLM 每个 split 共 256 回合，greedy 为 128 回合。只有一个训练种子。

| 方法 | ID 成功率 | OOD 成功率 | ID 残差面积 ↓ | OOD 残差面积 ↓ |
|---|---:|---:|---:|---:|
| SFT | 82.81% | 84.38% | 0.27952 | 0.25146 |
| GRPO-B baseline | 86.72% | 87.50% | 0.24779 | 0.23495 |
| Credit | 86.33% | 92.19% | 0.24824 | 0.21292 |
| Credit + Process Reward | 88.67% | 92.97% | 0.24046 | 0.21307 |
| 数值 greedy | 92.97% | 97.66% | 0.22881 | 0.19930 |

Credit 相对 baseline 的 OOD 成功率增加 **4.69 个百分点**，探索性配对 95% 区间为 [+0.39, +9.38]。Process 相对 Credit 的 OOD 增益为 **0.78 个百分点**，区间 [−2.34, +4.30]，额外收益尚不明确；ID 残差面积约降低 3.1%。三组非零梯度批次数分别为 69/68/97，不能仅凭更多非零梯度就认定泛化更好。

区间按题目重采样，每题先平均两个推理种子，OOD 按维度分层；不覆盖重新训练带来的波动，也未做多重比较修正。新增结果与下方原始 1,000/500 题的结果属于不同实验，不能跨表直接相减。

[12 月的 G=8 后续实验](reference/final_group8_20261205/INDEX.md) 中，Credit-8 相比 GRPO-8 的 ID/OOD 差异为 −1.17/+1.95 个百分点，对应区间 [−3.12, +0.39] / [−2.34, +6.25]，都包含零。该批次未训练 Process 组，也不支持稳定的 Credit 优势；G=8 在相同更新次数下使用两倍轨迹预算。这里保留后续结果，避免把早期 pilot 当作已充分验证的结论。

实验协议、逐回合评估、训练日志、配对区间、轨迹审计摘要和原始结果见 [实验索引](reference/step_reward_20261117/INDEX.md)。

## 如何复现

无需 GPU 即可检查数学模块和查看小例子：

```bash
git clone https://github.com/gaozhiweiPHD/KKT_LLM.git
cd KKT_LLM
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
bash scripts/reproduce.sh cpu
bash scripts/run.sh examples/active_set_demo.py
```

完整环境使用 Python 3.13.9：

```bash
python -m pip install -r requirements.lock.txt
python -m pip install -e . --no-deps
```

从头复现，在 GPU 机器或已分配的集群计算节点内运行：

```bash
bash scripts/reproduce.sh data
bash scripts/reproduce.sh train
bash scripts/reproduce.sh evaluate
```

也可下载 Release 中的数据、最终权重和原始轨迹，直接评估或审计，省去重新训练。具体下载、校验、安装、显存与恢复训练说明见 [复现指南](docs/REPRODUCING.md)。`reference/` 保留原始结果，新运行写入 `results/` 和 `report/`。

准备好原始数据、课程数据和 SFT adapter，安装完整训练/分析依赖后，在 GPU 上执行新增三组实验：

```bash
# 独立训练 baseline / credit / process，随后审计、统一评估并生成报告。
# 请使用新目录，脚本拒绝覆盖已有训练组。
bash scripts/run_step_reward_ablation.sh results/step_reward_repeat_seed42

# 单独训练 Process 组。
bash scripts/run.sh scripts/train_step_reward_ablation.py \
  --arm process --process-weight 0.1 --steps 200 \
  --sft checkpoints/sft/final --output results/process_new

# 完整依赖下的轻量 CPU 测试，无需模型权重或下载数据。
bash scripts/run.sh -m pytest -q tests/test_step_rewards.py \
  tests/test_group8.py tests/test_step_reward_evaluation.py
```

更完整的准备、逐阶段执行、G=8 配置和发布材料范围见[新增实验复现说明](docs/REPRODUCING.md#credit-and-process-reward-experiments)。旧 v0.1.0 Release 中的四个 adapter 仍是 SFT 与 GRPO A/B/C；本次提交新增代码和精选实验记录，不把旧权重称为 Credit/Process 权重。

## 原始 SFT / GRPO 结果与解释边界

统一采用 cold start、20 步上限、ID 1,000 题 / OOD 500 题、推理种子 11/22/33；下表为平均成功率。

| 方法 | ID | OOD |
|---|---:|---:|
| Zero-shot | 0.00% | 0.00% |
| SFT | 78.57% | 81.07% |
| GRPO-A | 84.63% | 90.73% |
| GRPO-B | 85.10% | 87.40% |
| GRPO-C | 83.93% | 89.33% |
| Greedy repair | 90.20% | 96.20% |
| Classical，20 次迭代 | 90.00% | 86.20% |
| OSQP，独立求解预算 | 100.00% | 100.00% |

这次实验中，GRPO-B 相比 SFT 的 ID 成功率提高 **6.53 个百分点**。所有学习模型只有一个训练种子；三个推理种子不代表三次独立重训。数值基线仍然很强，不能据此声称语言模型优于经典 QP 求解器。模型学习的是集合修复决策，候选解的线性代数计算由数值模块完成。

OOD 同时改变维度、条件数和约束数，不能用混合成功率单独判断某个维度的泛化。归一化容差证书也不等于精确算术证明。完整消融、时耗、原始/归一化残差和失败案例均保存在 [reference](reference/README.md)。
