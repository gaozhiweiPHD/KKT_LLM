import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from kkt_agent.io import dump_json, read_jsonl
from kkt_agent.step_rewards import padded_costs

METHODS = ["sft", "baseline", "credit", "process", "greedy"]
METRICS = [
    "success",
    "residual_area",
    "actions",
    "incorrect_stop",
    "cycle",
    "invalid_action_rate",
    "max_residual",
    "input_tokens",
    "output_tokens",
]


def per_problem(rows, metric):
    values = defaultdict(list)
    for r in rows:
        values[r["problem_id"]].append(float(r[metric]))
    return {k: float(np.mean(v)) for k, v in values.items()}


def paired_bootstrap(first, second, metric, strata=None):
    a = per_problem(first, metric)
    b = per_problem(second, metric)
    assert set(a) == set(b)
    ids = sorted(a)
    d = np.asarray([a[k] - b[k] for k in ids])
    rng = np.random.default_rng(20261117)
    if strata is None:
        indices = rng.integers(0, len(ids), size=(20000, len(ids)))
    else:
        groups = defaultdict(list)
        for i, k in enumerate(ids):
            groups[strata[k]].append(i)
        indices = np.concatenate(
            [rng.choice(v, size=(20000, len(v)), replace=True) for _, v in sorted(groups.items())],
            axis=1,
        )
    draws = d[indices].mean(axis=1)
    return {
        "difference": float(d.mean()),
        "ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
        "n_paired_problems": len(ids),
        "resamples": 20000,
        "unit": "problems, averaging inference seeds; not training seeds",
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="results/step_reward_20261117")
    a = p.parse_args()
    root = Path(a.root)
    ev = root / "evaluation"
    selection = json.loads((ev / "selection.json").read_text())
    data = {m: list(read_jsonl(ev / f"{m}.jsonl")) for m in METHODS}
    rows = []
    comparisons = []
    metadata = {r["problem_id"]: r for r in read_jsonl("data/test_ood.metadata.jsonl")}
    for split in ["test_id", "test_ood"]:
        grouped = {m: [r for r in data[m] if r["split"] == split] for m in METHODS}
        for m, records in grouped.items():
            assert len(records) == len(selection[split]) * (1 if m == "greedy" else 2)
            assert {r["problem_id"] for r in records} == set(selection[split])
            assert len({(r["problem_id"], r["seed"]) for r in records}) == len(records)
            assert all(r["certificate_rechecked"] for r in records)
            row = {
                "split": split,
                "method": m,
                "episodes": len(records),
                "problems": len(selection[split]),
            }
            row.update({k: float(np.mean([r[k] for r in records])) for k in METRICS})
            row["success_count"] = sum(r["success"] for r in records)
            row["invalid_actions"] = sum(r["invalid_actions"] for r in records)
            rows.append(row)
        strata = {k: v["n"] for k, v in metadata.items()} if split == "test_ood" else None
        for first, second in [
            ("credit", "baseline"),
            ("process", "credit"),
            ("process", "baseline"),
            ("baseline", "sft"),
        ]:
            for metric in ["success", "residual_area", "actions"]:
                comparisons.append(
                    {
                        "split": split,
                        "comparison": first + " - " + second,
                        "metric": metric,
                        **paired_bootstrap(grouped[first], grouped[second], metric, strata),
                    }
                )
    with (root / "summary.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    dump_json(root / "paired_comparisons.json", comparisons)
    training = {}
    task_sequences = []
    source_provenance = []
    for arm in ["baseline", "credit", "process"]:
        logs = list(read_jsonl(root / arm / "training.jsonl"))
        audit = json.loads((root / arm / "parameter_audit.json").read_text())
        source_provenance.append(json.loads((root / arm / "provenance.json").read_text()))
        assert len(logs) == 200 and audit["steps"] == 200 and audit["changed_parameters"] > 0
        assert all(np.isfinite(r["grad_norm"]) and r["initial_ratio_max_error"] == 0 for r in logs)
        task_sequences.append([(r["problem_id"], r["initial_active"], r["level"]) for r in logs])
        totals = {
            k: sum(r[k] for r in logs)
            for k in [
                "total_turns",
                "matched_turns",
                "later_turns",
                "matched_later_turns",
                "nonzero_later_turns",
                "optimized_action_tokens",
                "input_tokens",
                "output_tokens",
            ]
        }
        totals.update(
            updates=200,
            training_seconds=audit["seconds"],
            delta_l2=audit["delta_l2"],
            nonzero_gradient_updates=audit["updates_with_nonzero_gradient"],
        )
        totals["later_match_fraction"] = totals["matched_later_turns"] / max(
            1, totals["later_turns"]
        )
        totals["later_nonzero_fraction"] = totals["nonzero_later_turns"] / max(
            1, totals["later_turns"]
        )
        totals["equal_B_groups_with_area_variance"] = int(
            sum(
                np.std(r["base_rewards"]) < 1e-8 and np.std(r["residual_areas"]) > 1e-6
                for r in logs
            )
        )
        totals["per_level"] = {}
        for level in range(3):
            sub = [r for r in logs if r["level"] == level]
            total = sum(r["later_turns"] for r in sub)
            totals["per_level"][str(level)] = {
                "updates": len(sub),
                "later_match_fraction": sum(r["matched_later_turns"] for r in sub) / max(1, total),
                "later_nonzero_fraction": sum(r["nonzero_later_turns"] for r in sub)
                / max(1, total),
            }
        training[arm] = totals
    assert task_sequences[0] == task_sequences[1] == task_sequences[2]
    assert source_provenance[0] == source_provenance[1] == source_provenance[2]
    dump_json(root / "training_summary.json", training)
    report = [
        "KKT step-reward post-training pilot (2026-11-17)",
        "Qwen3-0.6B; same SFT adapter; 200 updates/arm; four trajectories/update; training seed 42.",
        "Evaluation: 128 ID + 128 OOD problems; inference seeds 11/22; empty active set; 20 actions.",
        "Every final x/lambda independently reverified. Identical sampled training tasks across arms.",
        "No test tuning or checkpoint selection. Intervals resample problems, not training seeds.",
        "",
        "split      method     success count   residual area   mean actions   wrong STOP   cycle",
    ]
    for r in rows:
        report.append(
            "{split:10} {method:10} {success_count:3}/{episodes:3}       "
            "{residual_area:.5f}         {actions:6.2f}       {incorrect_stop:.4f}     {cycle:.4f}".format(
                **r
            )
        )
    report += ["", "Paired differences with 95% intervals (success in percentage points):"]
    for c in comparisons:
        scale = 100 if c["metric"] == "success" else 1
        lo, hi = np.asarray(c["ci95"]) * scale
        report.append(
            "{} {:20} {:14}: {:+.4f} [{:+.4f}, {:+.4f}]".format(
                c["split"], c["comparison"], c["metric"], c["difference"] * scale, lo, hi
            )
        )
    report += ["", "Training diagnostics:"]
    for arm, t in training.items():
        report.append(
            "{}: {:.2f} min; LoRA delta L2={:.6f}; nonzero-gradient updates={}/200; "
            "intermediate matches={:.1f}%; intermediate nonzero matched advantages={:.1f}%.".format(
                arm,
                t["training_seconds"] / 60,
                t["delta_l2"],
                t["nonzero_gradient_updates"],
                100 * t["later_match_fraction"],
                100 * t["later_nonzero_fraction"],
            )
        )
    report += [
        "",
        "Interpretation limits:",
        "One training seed and a small held-out subset; this is not a full multi-seed benchmark.",
        "Credit uses a state-conditioned group-relative estimator. Sparse matching can limit credit.",
        "Baseline coverage is hypothetical matched coverage; its actual advantages are trajectory-wide.",
        "Potential differences telescope: dense decomposition alone adds no new objective information.",
        "Process changes the objective by a fixed-horizon residual area penalty, eta=0.1.",
        "Group standardization can amplify small residual differences; eta bounds return cost, not gradient fraction.",
        "Equal update/trajectory/task budgets do not imply equal tokens or wall-clock cost.",
        "Short failed episodes can reduce mean actions; interpret with success and wrong STOP.",
        "Greedy is an external numerical reference, not a training teacher in these updates.",
        "",
        "Artifacts: summary.csv, paired_comparisons.json, training_summary.json, residual_paths.png,",
        "evaluation/*_traces.jsonl, */training.jsonl, */rollouts.jsonl, */final/.",
    ]
    (root / "REPORT.txt").write_text("\n".join(report) + "\n")
    print("\n".join(report), flush=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {
        "sft": "#777777",
        "baseline": "#4477aa",
        "credit": "#ee7733",
        "process": "#228833",
        "greedy": "#aa3377",
    }
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, split in zip(axes, ["test_id", "test_ood"]):
        for method in METHODS:
            traces = [r for r in read_jsonl(ev / f"{method}_traces.jsonl") if r["split"] == split]
            curves = np.asarray([padded_costs(t["history"], 20) for t in traces])
            ax.plot(np.arange(1, 21), curves.mean(axis=0), label=method, color=colors[method])
        ax.set(title=split, xlabel="Action step", xlim=(1, 20), ylim=(0, None))
        ax.grid(alpha=0.2)
        ax.legend(frameon=False)
    axes[0].set_ylabel("Mean bounded log KKT residual (failure tail retained)")
    fig.suptitle("KKT post-training pilot: fixed-horizon residual paths")
    fig.tight_layout()
    fig.savefig(root / "residual_paths.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
