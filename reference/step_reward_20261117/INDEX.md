# Credit and Process Reward evidence — 2026-11-17

This directory preserves selected records from the original matched three-arm experiment. The method is explained in [README](../../README.md) and [README_ZH](../../README_ZH.md); commands are in the [reproduction guide](../../docs/REPRODUCING.md#credit-and-process-reward-experiments).

| Files | Contents |
|---|---|
| [EXPERIMENT_PROTOCOL.txt](EXPERIMENT_PROTOCOL.txt) | Training/evaluation protocol and evaluation batch-size amendment |
| [RESULTS_ZH.txt](RESULTS_ZH.txt), [REPORT.txt](REPORT.txt) | Original conclusions and numerical report |
| [summary.csv](summary.csv), [paired_comparisons.json](paired_comparisons.json) | Per-method aggregates and paired bootstrap intervals |
| [training_summary.json](training_summary.json) | Gradient, matching-coverage, and cost diagnostics |
| [evaluation/selection.json](evaluation/selection.json) | Fixed 128 ID / 128 OOD subset and source hashes |
| `evaluation/{sft,baseline,credit,process,greedy}.jsonl` | All 2,304 evaluation records; certificate checks were performed during the original evaluation |
| [evaluation/ood_metadata.jsonl](evaluation/ood_metadata.jsonl) | Selected OOD strata for independently recomputing the paired intervals |
| `evaluation/*_runtime.json` | Batch size, inference seeds, and elapsed time |
| `{baseline,credit,process}/training.jsonl` | All 200 group updates per arm |
| `{baseline,credit,process}/{config,provenance,parameter_audit}.json` | Settings, original input/source hashes, and actual LoRA parameter changes |
| `*_trajectory_audit.json` | Historical recomputation of 800 training trajectories per arm |
| [matched_length_path_example.json](matched_length_path_example.json) | Two five-action successful paths with equal B and different residual areas |
| [source_manifest.json](source_manifest.json) | Hashes of imported working source before release adjustments |
| [evidence_manifest.json](evidence_manifest.json) | SHA-256 of imported evidence here and in the December follow-up |

These records have not been combined with the original full-test benchmark or the later December study. All learned policies have one training seed (42). Confidence intervals resample problems after averaging inference seeds; they do not measure variation across independently trained models.

The original report refers to full rollout traces, adapter directories, source snapshots, figures, and an abandoned partial evaluation in the research workspace. Those large/unselected files are not included here. In particular, the `certificate_rechecked` labels and trajectory-audit summaries describe historical checks; reproducing them requires the full candidate/token histories. The episode records allow independent aggregation of success rates and paired comparisons. Training logs allow recomputation of gradient-count and state-coverage summaries.

The old v0.1.0 release contains the original data/SFT/GRPO artifacts, not Credit or Process adapters. The new source can retrain these arms from the shared SFT adapter. Release portability changes preserve the reward/advantage mathematics; the original run hashes remain in `provenance.json`.

Recompute the committed aggregates and all 24 paired comparisons with numerical dependencies only (no models or downloaded datasets):

```bash
bash scripts/run.sh scripts/audit_step_reward_reference.py
```
