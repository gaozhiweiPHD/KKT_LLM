# KKT_LLM

[中文](README_ZH.md) · [Method](docs/METHOD.md) · [Reproduction guide](docs/REPRODUCING.md)

Qwen3-0.6B chooses which constraints to add or drop in a strictly convex quadratic program. A numerical solver computes the candidate solution and multipliers after each edit. The model has 20 decisions, including `STOP`. A run succeeds when all four scaled KKT residuals are at most `1e-5` at that stop.

## Reproduce the table

From the repository root, run this command with Python 3.11 or later. It uses the standard library and the [saved evaluation records](reference/step_reward_20261117/evaluation).

```bash
python scripts/results.py
```

| Policy | ID success | OOD success | ID residual area | OOD residual area |
|---|---:|---:|---:|---:|
| SFT | 82.81% | 84.38% | 0.2795 | 0.2515 |
| GRPO | 86.72% | 87.50% | 0.2478 | 0.2349 |
| Credit | 86.33% | 92.19% | 0.2482 | 0.2129 |
| Process | 88.67% | 92.97% | 0.2405 | 0.2131 |
| Greedy | 92.97% | 97.66% | 0.2288 | 0.1993 |

Each split contains 128 problems. The learned policies use inference seeds 11 and 22, giving 256 attempts per split. Greedy runs once per problem. All policies start with an empty working set. Residual area averages the scaled error cost over 20 decisions. Lower values mean the solver spent less of the budget far from a solution.

On the OOD split, Credit solved 12 more runs than GRPO. Process added two more successes over Credit. The [paired intervals](reference/step_reward_20261117/REPORT.txt) include zero for that second comparison. Each policy was trained once.

## Why compare these policies?

Suppose two runs add the same constraint. One stops at a verified solution. The other drops that constraint and fails. Should the two additions receive opposite feedback?

- **SFT** learns from a teacher that knows the optimal working set.
- **GRPO** gives every action in a run the same advantage.
- **Credit** compares future returns at matching states. A decision with no match gets zero advantage. The total reward stays the same as GRPO.
- **Process** uses Credit and subtracts 0.1 times the residual area from the total reward.
- **Greedy** uses multipliers and constraint violations directly. It can try several linear solves before choosing a row.

Start with [the environment](kkt_agent/active_set_env.py) and [the KKT check](kkt_agent/kkt_verifier.py). The [step rewards](kkt_agent/step_rewards.py) determine the advantage of each decision. The [GRPO update](kkt_agent/grpo.py) applies it to generated tokens.

## Run the code

For a CPU demo and numerical tests, use a fresh Python environment.

```bash
python -m pip install -e '.[dev]'
bash scripts/run.sh examples/active_set_demo.py
bash scripts/reproduce.sh cpu
bash scripts/run.sh scripts/audit_step_reward_reference.py
```

To train the five-policy comparison, use a fresh checkout and a CUDA GPU. The [setup guide](docs/REPRODUCING.md) lists the recorded versions and the [release files](docs/ARTIFACTS.md) available for reuse.

```bash
python -m pip install -e '.[train,analysis,dev]'
bash scripts/reproduce.sh data
bash scripts/reproduce.sh sft
bash scripts/reproduce.sh posttrain results/seed42
python scripts/results.py --root results/seed42
```

Training uses 5,000 problems with 12 variables and 30–40 inequalities. The first 12,000 of 54,307 teacher decisions form the SFT pool. SFT takes 200 updates with four examples per update. GRPO, Credit and Process each start from that same rank-8 LoRA adapter and use seed 42 for 200 groups of four attempts. The OOD split contains 64 problems with condition number 10,000 and 64 with 16 variables.

The [full test benchmark](reference/results/comparison.csv) used 1,000 ID problems and three inference seeds. Its ID rates were 78.57% for SFT and 85.10% for GRPO-B. The [group-size experiment](reference/final_group8_20261205/INDEX.md) also has its own evaluation records.
