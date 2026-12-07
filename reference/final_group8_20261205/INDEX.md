# Group-size follow-up — 2026-12-05

These are selected summaries from a later experiment, retained to contextualize the November credit/process pilot. [RESULT.txt](RESULT.txt) explains the complete setup and interpretation in Chinese. [core_results.csv](core_results.csv), [paired_comparisons.json](paired_comparisons.json), [training_diagnostics.json](training_diagnostics.json), and [actual_costs.json](actual_costs.json) contain the reported metrics. [protocol.json](protocol.json) and [audit.json](audit.json) preserve the original protocol and audit summary.

Only GRPO-8 and Credit-8 were newly trained in this study: 200 updates, 8 trajectories per update, shared SFT initialization, seed 42, original curriculum, and reward B. SFT/GRPO-4/Credit-4/PPO-4/greedy evaluations shown in its table were reused from a separate December companion experiment. They are not the November three-arm records. There was no Process Reward arm in this follow-up.

Credit-8 minus GRPO-8: ID −1.17 percentage points (95% interval [−3.12, +0.39]); OOD +1.95 ([−2.34, +6.25]). Both intervals include zero. G=8 versus G=4 also doubles the sampled trajectory budget at a fixed 200 updates. These results do not establish a robust credit advantage or isolate group size from sampling cost.

This directory includes summaries, not trained weights, raw episode records, rollout traces, or the companion actor-critic training driver. The generic three-arm trainer supports `configs/grpo_group8.yaml` for a new G=8 run; that command is not an exact reproduction of this separate study. Imported file hashes are in the [evidence manifest](../step_reward_20261117/evidence_manifest.json).
