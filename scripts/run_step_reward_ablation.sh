#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Honor caller-provided offline settings; allow first-time model downloads.
root="${1:-results/step_reward_20261117}"
for arm in baseline credit process; do
  if [[ -e "$root/$arm" ]]; then
    echo "Refusing to overwrite $root/$arm; pass a fresh output root as the first argument." >&2
    exit 1
  fi
done
mkdir -p "$root"
bash scripts/run.sh scripts/evaluate_step_reward_ablation.py --root "$root" --batch-size 32 --prepare-only > "$root/selection.stdout.log"
for arm in baseline credit process; do
  bash scripts/run.sh scripts/train_step_reward_ablation.py --arm "$arm" --steps 200 --output "$root/$arm" 2>&1 | tee "$root/$arm.stdout.log"
done
bash scripts/run.sh scripts/audit_step_reward_ablation.py --root "$root" 2>&1 | tee "$root/trajectory_audit.stdout.log"
bash scripts/run.sh scripts/evaluate_step_reward_ablation.py --root "$root" --batch-size 32 2>&1 | tee "$root/evaluation.stdout.log"
bash scripts/run.sh scripts/report_step_reward_ablation.py --root "$root" 2>&1 | tee "$root/report.stdout.log"
