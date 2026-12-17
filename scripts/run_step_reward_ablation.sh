#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
root="${1:-results/step_reward_20261117}"
for arm in baseline credit process evaluation; do
  if [[ -e "$root/$arm" ]]; then
    echo "Refusing to overwrite $root/$arm; pass a fresh output root as the first argument." >&2
    exit 1
  fi
done
if [[ ! -f checkpoints/sft/final/adapter_model.safetensors ]]; then
  echo "Missing SFT adapter. Run bash scripts/reproduce.sh sft first." >&2
  exit 1
fi
mkdir -p "$root"
run() { bash scripts/run.sh "$@"; }
run scripts/evaluate_step_reward_ablation.py --root "$root" --batch-size 32 --prepare-only > "$root/selection.stdout.log"
for arm in baseline credit process; do
  run scripts/train_step_reward_ablation.py --arm "$arm" --steps 200 --output "$root/$arm" 2>&1 | tee "$root/$arm.stdout.log"
done
run scripts/audit_step_reward_ablation.py --root "$root" 2>&1 | tee "$root/trajectory_audit.stdout.log"
run scripts/evaluate_step_reward_ablation.py --root "$root" --batch-size 32 2>&1 | tee "$root/evaluation.stdout.log"
run scripts/report_step_reward_ablation.py --root "$root" 2>&1 | tee "$root/report.stdout.log"
run scripts/results.py --root "$root"
