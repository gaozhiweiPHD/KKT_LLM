# Method and evaluation contract

## Problem and certificate

For a strictly convex QP, minimize $f(x)=\tfrac12x^\top Qx+c^\top x$ subject to $Ax\le b$, with symmetric positive definite $Q$. The KKT conditions are

$$Qx+c+A^\top\lambda=0,\quad Ax\le b,\quad\lambda\ge0,\quad\lambda\odot(Ax-b)=0.$$

If these hold exactly, then for any feasible $y$,

$$f(y)-f(x)=\lambda^\top(b-Ay)+\tfrac12(y-x)^\top Q(y-x)\ge0.$$

Positive definiteness makes the primal optimum unique. The numerical verifier instead accepts four normalized residuals individually at tolerance $10^{-5}$; that is an approximate certificate, not an exact proof or a universal absolute solution-error bound.

Set $X=\max(1,\|x\|_\infty)$, $a_i=\|A_i\|_1$, $G=\|Q\|_\infty X+\|c\|_\infty$, $P_i=a_iX+|b_i|$. The residuals are

$$r_s=\frac{\|Qx+c+A^\top\lambda\|_\infty}{G},\quad
r_p=\max_i\frac{(A_ix-b_i)_+}{P_i},$$
$$r_d=\max_i\frac{(-\lambda_i)_+a_i}{G},\quad
r_c=\max_i\frac{|\lambda_i(A_ix-b_i)|}{GX}.$$

The code floors denominators at the smallest positive normal float and rejects nonfinite candidates. Positive objective scaling and positive constraint-row scaling, with matching multiplier transformations, preserve these normalized residuals up to floating-point effects. Raw residuals are also recorded. See `kkt_agent/kkt_verifier.py`.

## Policy / solver boundary

For active indices $I$, solve the equality-constrained QP using Cholesky factors of $Q$ and a scaled Schur complement. Algebraically,

$$S\lambda_I=-b_I-A_IQ^{-1}c,\quad S=A_IQ^{-1}A_I^\top,\quad x=-Q^{-1}(c+A_I^\top\lambda_I).$$

The implementation uses linear solves, not explicit inverses. It checks rank, conditioning and equality residuals. An illegal or numerically inadmissible action consumes a step and leaves the state unchanged. A candidate subproblem solution need not be feasible for the original inequalities.

The compact policy sees the active set, normalized violated constraints, active multipliers, certificate residuals, step count and last error. It does not see oracle solutions or the full constraint geometry. The environment persists between actions; the compact policy is reactive to the latest state. Full-matrix conversation mode is available but was not evaluated in the recorded experiment.

Each episode permits 20 actions including STOP. Success requires explicit STOP and a passing certificate. Incorrect STOP, exhausted budget, cycles and numerical errors are distinct outcomes. A valid candidate without STOP is not agent success. Repeated active sets terminate after four visits. This heuristic repair environment has no general global-convergence guarantee; the separate classical baseline implements phase-I feasibility, feasible directions and blocking-constraint line search.

## Data and oracle isolation

The generator samples a known primal/dual optimum, positive inactive slacks, full-row-rank active constraints and a positive definite Hessian, then constructs $b$ and $c$ to satisfy KKT. Every saved problem is independently checked with OSQP. Public QPs, oracle solutions, difficulty metadata and numerical audits are stored separately.

| Split | Count | Seeds | Scope |
|---|---:|---|---|
| train | 5,000 | 10,000,000 + index | n=12, m=30–40, condition 10/100/1000 |
| validation | 500 | 20,000,000 + index | Same nominal distribution |
| test_id | 1,000 | 30,000,000 + index | Same nominal distribution |
| test_ood | 500 | 40,000,000 + index | n=12 with condition 10,000; or n=16 with m=30–40 / 45–50 |

Families are standard, small-slack, nearly-active and correlated. Offline teacher trajectories and curriculum construction may read training oracles. Online models receive public numerical observations and their initial repair state. Evaluation is always cold start; difficulty metadata is attached for subsequent stratification.

## SFT and GRPO

Qwen3-0.6B is pinned to `configs/model_revision.txt`. LoRA adapts q/k/v/o projections with rank 8, alpha 16 and dropout 0. SFT uses completion-only cross-entropy in TRL, learning action and EOS tokens from teacher trajectories. The default run uses the first 12,000 supervised states, 200 optimizer steps, batch size 1 and gradient accumulation 4.

The main GRPO implementation is custom (`kkt_agent/grpo.py`). For each sampled QP and initial active set it generates four complete trajectories before updating, with temperature 0.7, top_p=1, top_k=0 and at most 12 new tokens per action. Observation tokens are masked out of the objective. Let $R_g$ be terminal reward and

$$\hat A_g=\frac{R_g-\bar R}{\operatorname{std}_{pop}(R)+10^{-4}}.$$

The loss averages the clipped policy surrogate over tokens within each trajectory, then over trajectories, with clip range [0.8, 1.2] and KL coefficient zero. One on-policy update uses a detached replay-probability denominator: initial ratios are exactly one, but the numerator remains differentiable. A near-zero scalar loss can therefore have a nonzero gradient. Zero-variance groups supply no policy-gradient signal. Sampling and replay log probabilities are both saved to expose FP16/batch-shape differences.

With $V=r_s+r_p+r_d+r_c$ and $S$ the successful-STOP indicator:

$$R_A=S,$$
$$R_B=S+0.5\,\operatorname{clip}(\log(1+V_0)-\log(1+V_T),-1,1),$$
$$R_C=R_B-0.01\,N_{actions}-0.05\,N_{invalid}.$$

A/B have no extra invalid-action penalty, although invalid actions consume budget. Exact equality solves make stationarity and complementarity nearly zero; primal and dual feasibility provide most of the changing residual signal.

The curriculum uses 40 near-correct updates with horizon 4, 60 mixed-error updates with horizon 12, then 100 cold-start updates with horizon 20. Validation remains cold start. The three reward variants start independently from the same SFT adapter and use the same task-sampling seed.

## What the evidence supports

The reference experiment contains actual parameter updates, gradient audits, rollout logs and independent test certificates. It supports a gain over SFT for this model, budget and training seed. It does not establish multi-seed robustness, superiority to numerical solvers, or a decisive ranking of dense versus binary rewards. Syntax learning and decision learning are partly confounded in the zero-shot comparison. Nearly active constraints and normalized tolerance can permit different acceptable active sets.

The optional `train_grpo_trl.py` backend uses a tool-call dialect and requires separately trained tool-format SFT. It has not been validated end to end and is not a substitute for the main reproduction route.


## Same-state credit and process rewards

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

This is different from C's action-count penalty. In a [recorded equal-length example](../reference/step_reward_20261117/matched_length_path_example.json), both trajectories succeed in five actions with B = 1.0032424, but their residual areas are 0.06762 and 0.12044. Process Reward prefers the first path. The coefficient 0.1 bounds the total penalty to [0, 0.1]; after group standardization it does **not** bound the process contribution to 10% of the gradient.
