# KKT_LLM: learning active-set repair with verifiable feedback

[中文介绍](README_ZH.md) · [Reproduction guide](docs/REPRODUCING.md) · [Method](docs/METHOD.md) · [Original experiment](reference/report/research_report.md) · [Credit/process evidence](reference/step_reward_20261117/INDEX.md)

**Can mathematical optimality checks teach a language model to make better optimization decisions?** This project studies that question using Qwen3-0.6B, LoRA supervised fine-tuning (SFT), multi-turn group relative policy optimization (GRPO), **same-state credit assignment**, and **KKT process rewards** on strictly convex quadratic programs.

The language model chooses **`ADD(i)`, `DROP(i)`, or `STOP`** to repair an active constraint set. A numerical solver computes the candidate primal/dual variables. An independent verifier checks all four Karush–Kuhn–Tucker (KKT) conditions and supplies feedback and rewards. The learning task is the discrete repair policy; numerical linear algebra remains in the solver.

```mermaid
flowchart LR
    Q[Public quadratic program] --> E[Active-set environment]
    E --> S[Equality-constrained numerical solve]
    S --> V[KKT verifier]
    V --> O[Residuals and active multipliers]
    O --> L[Qwen3 + LoRA policy]
    L --> A[ADD / DROP / STOP]
    A --> E
    Teacher[Offline oracle teacher] --> SFT[SFT action-token training]
    SFT --> L
    V --> R[Reward A / B / C]
    R --> G[GRPO: trajectory advantage]
    V --> D[Signed residual changes + terminal correction]
    D --> C[Credit: same-state return-to-go]
    D --> P[Process: credit + residual-area penalty]
    G --> U[LoRA policy update]
    C --> U
    P --> U
    U --> L
```

## What is included

- Deterministic generation of 7,000 feasible QPs, with separately stored oracle labels and independent OSQP validation.
- A numerically checked repair environment, scale-normalized KKT certificates, and random/greedy/classical/OSQP baselines.
- Oracle-teacher SFT, custom multi-turn GRPO A/B/C, and checkpoint resume for the original GRPO trainer.
- Same-state credit assignment and verifier-derived process rewards, with a matched three-arm trainer, evaluation, audits, and saved evidence.
- Matched evaluation, saved episode-level results, training diagnostics, figures, and success/failure case studies.
- Release attachments containing the original data, four trained adapters, and raw evidence; the base Qwen weights are downloaded separately from Hugging Face at a fixed revision.

## Quick start: CPU only

Requires Python 3.11 or newer; the recorded environment uses Python 3.13.9.

```bash
git clone https://github.com/gaozhiweiPHD/KKT_LLM.git
cd KKT_LLM
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
bash scripts/reproduce.sh cpu
bash scripts/run.sh examples/active_set_demo.py
```

The demo solves a two-variable box-constrained QP and prints each repair action. It ends with `x = [1, 1]`, `success = True`, and a passing certificate. It uses the greedy baseline to illustrate the environment; it does not load or evaluate a language model.

For the recorded training environment, use Python **3.13.9** and `requirements.lock.txt`. The lightweight installation above validates the numerical components and omits PyTorch-dependent tests. See the [three reproduction routes](docs/REPRODUCING.md): inspect saved evidence, evaluate the trained adapters, or retrain everything.

## Main idea

We solve

$$\min_x \frac12 x^\top Qx+c^\top x\quad\text{subject to}\quad Ax\leq b,\qquad Q\succ0.$$

An active-set hypothesis determines an equality-constrained subproblem. Its solution may violate an inactive constraint or produce a negative multiplier. The policy uses these residuals to decide what to add or drop. Only an explicit `STOP` with **all four normalized KKT residuals ≤ 1e-5** counts as agent success. Exact KKT conditions imply the unique global primal optimum; the implemented floating-point check is an approximate certificate.

SFT first teaches the action format and repair decisions. GRPO then samples four complete trajectories from the same QP and initial set and updates the LoRA policy using group-relative terminal rewards:

| Reward | Definition |
|---|---|
| A | 1 for verified successful STOP, otherwise 0 |
| B | A + 0.5 × clipped log KKT-merit improvement |
| C | B − 0.01 × actions − 0.05 × invalid actions |

The main GRPO backend is implemented in `kkt_agent/grpo.py`; SFT uses TRL's `SFTTrainer`. The separate TRL tool-calling backend is experimental and was **not** part of the reported runs.

## How SFT, GRPO, credit, and process rewards fit together

**SFT provides the common initialization. Each RL arm starts independently from that same SFT adapter.** The comparison is not a sequential chain of GRPO → credit → process checkpoints. All arms use the same Qwen action policy, numerical environment, and KKT verifier.

| Stage / arm | Training target | Where the learning signal goes | Entry point |
|---|---|---|---|
| SFT | Offline oracle-teacher actions | Completion-only cross-entropy on action/EOS tokens | `scripts/train_sft.py` |
| Original GRPO A/B/C | One scalar trajectory return | One group-relative advantage, shared by every action token in a trajectory | `scripts/train_grpo.py` |
| New `baseline` | Original reward B | Same trajectory-level GRPO advantage | `scripts/train_step_reward_ablation.py --arm baseline` |
| New `credit` | Exactly the same total return B | Return-to-go normalized among visits to the same environment state | `scripts/train_step_reward_ablation.py --arm credit` |
| New `process` | B minus fixed-horizon residual area | Same credit estimator, using the process-adjusted return-to-go | `scripts/train_step_reward_ablation.py --arm process` |

SFT teaches the action language and repair behavior: only generated action/EOS tokens are targets; observations are context. The recorded setup uses LoRA rank 8 / alpha 16 on q/k/v/o projections, completion-only SFT on the first 12,000 teacher states, and 200 updates. Oracle labels also construct the offline training curriculum. Online rollouts, rewards, and advantages do not read oracle solutions. Held-out evaluation starts from an empty active set.

### 1. Original GRPO: compare complete trajectories

For a group of $G=4$ trajectories from one QP and initial state, GRPO computes

$$A_g=\frac{R_g-\operatorname{mean}(R)}{\operatorname{std}_{pop}(R)+10^{-4}}.$$

Every generated token in trajectory $g$ receives $A_g$. A/B/C change the scalar return, while preserving this assignment rule. Let $V_t$ be the sum of the four normalized KKT residuals, and $S$ indicate a verified successful STOP. In particular,

$$R_B=S+0.5\,\operatorname{clip}\!\left(\log(1+V_0)-\log(1+V_T),-1,1\right).$$

B evaluates the endpoints. Two trajectories with the same start, terminal merit, and success can get the same B even if their intermediate paths differ.

### 2. Credit: keep reward B, change per-action advantages

The implementation is **same-state Monte Carlo credit assignment**, without a learned value network or extra counterfactual rollouts. First decompose B into signed step rewards. For action $t=1,\ldots,T$,

$$\Phi_t=\log(1+V_t),\qquad d_t=0.5(\Phi_{t-1}-\Phi_t),$$

$$r_t^{credit}=d_t+\mathbf{1}_{t=T}\left(R_B-\sum_{j=1}^{T}d_j\right),\qquad
\sum_{t=1}^{T}r_t^{credit}=R_B.$$

The terminal correction includes successful STOP and the original **global** clipping. Individual signed differences are not clipped: worsening a residual gives a negative contribution, so an improvement/worsening cycle cannot collect free shaping reward. Nonfinite merit histories fall back to placing B at the terminal action.

Next compute undiscounted return-to-go $G_{g,t}=\sum_{j=t}^{T_g}r_{g,j}^{credit}$. For visits to the same **pre-action** state $s$ within the sampled group,

$$A_{g,t}=\frac{G_{g,t}-\operatorname{mean}_{(i,j)\in\mathcal C(s)}G_{i,j}}
{\operatorname{std}_{pop,(i,j)\in\mathcal C(s)}G_{i,j}+10^{-4}}.$$

The state key contains QP ID, active set, step, horizon, tolerance, last error, and all active-set visit counters. Matching only the step number or active set would compare states with different remaining budgets or cycle-termination behavior. These bookkeeping fields define the estimator's groups; they do not add oracle information to the policy prompt.

A singleton state gets **zero advantage**; a matched group with identical returns also gets zero. All tokens of an action share its per-action advantage. At the common root, this agrees with the B baseline. At later states, sparse matching can remove much of the training signal. The signed decomposition alone does not create new objective information; the experimental change is how future returns are compared and assigned to actions.

### 3. Process Reward: add a path-quality objective

Here **Process Reward is calculated directly by the KKT verifier**, not by a separately trained process reward model (PRM). It extends the credit arm with a bounded cost for spending time at large residuals.

For a post-action state, let $\rho_t$ be the maximum of the four normalized residuals and $\tau=10^{-5}$. Set $c_t=0$ for a passing certificate, $c_t=1$ for invalid/nonfinite residuals; otherwise,

$$c_t=\operatorname{clip}\!\left(\frac{\log(1+\rho_t/\tau)}{\log(1+1/\tau)},0,1\right).$$

Use the scheduled episode horizon $H$, rather than the observed episode length $T$, to compute

$$\mathrm{Area}=\frac{\sum_{t=1}^{T}c_t+(H-T)c_{tail}}{H},\qquad
R_{process}=R_B-\eta\,\mathrm{Area},\quad\eta=0.1.$$

After successful STOP, $c_{tail}=0$. After failure, $c_{tail}=c_T$. Failure therefore retains its final residual cost through the remaining horizon: an early failed STOP cannot simply avoid future cost. A passing numerical candidate has zero residual cost, but still needs explicit STOP for the success reward.

The code subtracts $\eta c_t/H$ at each action and folds the remaining tail cost into the terminal action. It then uses **the same matched-state advantage estimator as credit**. Thus the three-arm comparison separates the assignment rule (`baseline` versus `credit`) from adding a path objective (`credit` versus `process`).

This is different from C's action-count penalty. In a [recorded equal-length example](reference/step_reward_20261117/matched_length_path_example.json), both trajectories succeed in five actions with B = 1.0032424, but their residual areas are 0.06762 and 0.12044. Process Reward prefers the first path. The coefficient 0.1 bounds the total penalty to [0, 0.1]; after group standardization it does **not** bound the process contribution to 10% of the gradient.

### Shared update and reproduction

All three new arms retain the original action-token objective: average over generated tokens within each trajectory, then over trajectories; one on-policy optimizer update per group, clip epsilon 0.2, KL coefficient zero, temperature 0.7, and learning rate 1e-5. For the single-update implementation, the replay denominator is detached so the initial ratio is exactly one while the numerator remains differentiable. Observations never enter the policy loss. See [`grpo_update`](kkt_agent/grpo.py) and [`step_rewards` / `matched_advantages`](kkt_agent/step_rewards.py).

The matched pilot uses 200 updates per arm, four trajectories per update, training seed 42, and identical sampled training tasks. Horizons are 4 for updates 1–40, 12 for 41–100, and 20 for 101–200. Each arm starts at `checkpoints/sft/final`; neither GRPO-B nor another new arm is its initialization.

After installing the full training/analysis environment and preparing/restoring data plus the SFT adapter, run on a GPU:

```bash
# Runs baseline, credit, process, training-trajectory audits, matched evaluation, and report.
# Choose a fresh directory; existing arm directories are refused.
bash scripts/run_step_reward_ablation.sh results/step_reward_repeat_seed42

# Or train a single arm.
bash scripts/run.sh scripts/train_step_reward_ablation.py \
  --arm process --process-weight 0.1 --steps 200 \
  --sft checkpoints/sft/final --output results/process_new

# Small CPU tests with the full dependencies; no model weights or dataset needed.
bash scripts/run.sh -m pytest -q tests/test_step_rewards.py \
  tests/test_group8.py tests/test_step_reward_evaluation.py
```

The original SFT/GRPO reproduction routes still apply. The [extended reproduction guide](docs/REPRODUCING.md#credit-and-process-reward-experiments) explains preparation, evaluation, group-size settings, and which saved artifacts are included. No new training is needed to read the evidence below.

## Credit and Process Reward: matched pilot (2026-11-17)

This is a separate **128 ID + 128 OOD problem** comparison, inference seeds 11/22, batch size 32, cold starts, and at most 20 actions. All learned arms have one training seed (42). Each LLM row has 256 episodes per split; greedy has 128. Do not subtract these values from the original full-test table below.

| Method | ID success | OOD success | ID residual area ↓ | OOD residual area ↓ |
|---|---:|---:|---:|---:|
| SFT | 82.81% | 84.38% | 0.27952 | 0.25146 |
| GRPO-B baseline | 86.72% | 87.50% | 0.24779 | 0.23495 |
| Credit | 86.33% | 92.19% | 0.24824 | 0.21292 |
| Credit + Process Reward | 88.67% | 92.97% | 0.24046 | 0.21307 |
| Numerical greedy | 92.97% | 97.66% | 0.22881 | 0.19930 |

Credit minus baseline has an OOD success difference of **+4.69 percentage points**, with an exploratory paired 95% interval of [+0.39, +9.38]. Process minus credit has an OOD difference of **+0.78 points**, interval [−2.34, +4.30], so added OOD benefit is unresolved. The process arm reduces ID residual area relative to credit by about 3.1%. Nonzero-gradient batches are 69/68/97 for baseline/credit/process; more such batches alone do not establish better generalization.

The intervals bootstrap problems after averaging inference seeds, stratifying OOD by dimension. They do not cover training-seed variation and have no multiple-comparison correction. Numerical greedy remains stronger. [Per-episode records, training logs, tables, paired comparisons, and audit summaries](reference/step_reward_20261117/INDEX.md) are committed together.

A later [December group-size follow-up](reference/final_group8_20261205/INDEX.md) found Credit-8 versus GRPO-8 differences of −1.17 points ID (95% interval [−3.12, +0.39]) and +1.95 points OOD ([−2.34, +6.25]). Both intervals include zero. It used a separate training/evaluation batch and did not include a process arm; it does not establish a robust credit advantage. G=8 doubles sampled trajectories relative to G=4 at the same update count.

## Original SFT and GRPO results

Cold starts, at most 20 agent actions including STOP, 1,000 ID and 500 OOD problems, inference seeds 11/22/33. Values below are mean verified success rates. **All learned policies have only one training seed (42).**

| Method | ID | OOD |
|---|---:|---:|
| Qwen3 zero-shot | 0.00% | 0.00% |
| SFT | 78.57% | 81.07% |
| SFT + GRPO-A | 84.63% | 90.73% |
| SFT + GRPO-B | 85.10% | 87.40% |
| SFT + GRPO-C | 83.93% | 89.33% |
| Greedy repair | 90.20% | 96.20% |
| Classical active-set, 20 iterations | 90.00% | 86.20% |
| OSQP, independent solver budget | 100.00% | 100.00% |

GRPO-B improved ID success by **6.53 percentage points** over SFT in this run. Numerical baselines remain strong, and these results do not establish a robust ranking between reward variants or a speed advantage over QP solvers. OOD mixes dimensions, condition numbers, and constraint counts; its higher aggregate success is not evidence that every OOD case is harder. Full uncertainty, costs, tolerance sensitivity and limitations are in the [report](reference/report/research_report.md) and [comparison CSV](reference/results/comparison.csv).

## Repository map

| Path | Purpose |
|---|---|
| `kkt_agent/` | Generator, solvers, verifier, environment, policies, GRPO and step rewards |
| `configs/` | SFT/GRPO hyperparameters and fixed base-model revision |
| `scripts/reproduce.sh` | CPU, data, training, evaluation and audit stages |
| `examples/active_set_demo.py` | Small, inspectable numerical example |
| `tests/` | Numerical invariants, action contract, rewards and GRPO gradients |
| `docs/` | Method, reproduction, artifacts and packaging notes |
| `reference/` | Original evidence plus separately labeled credit/process and group-size experiments |
| `data/`, `checkpoints/`, `results/`, `report/` | Downloaded/generated working files; excluded from Git |

The original experiment used one Quadro RTX 6000, FP16, LoRA rank 8 / alpha 16 (2,293,760 trainable parameters), 200 SFT updates and 200 updates for each GRPO variant. The reference SFT run read 12,000 supervised states and made about 800 sample presentations; it did not train over the entire teacher corpus.

See [METHOD.md](docs/METHOD.md) for oracle isolation, the certificate, observation limits and the GRPO objective, and [ARTIFACTS.md](docs/ARTIFACTS.md) for checksums and archive contents.
