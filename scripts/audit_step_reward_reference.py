import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from report_step_reward_ablation import paired_bootstrap


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def audit(root):
    manifest = json.loads((root / "evidence_manifest.json").read_text())
    for name, digest in manifest.items():
        assert hashlib.sha256((root.parent / name).read_bytes()).hexdigest() == digest, name
    methods = ["sft", "baseline", "credit", "process", "greedy"]
    data = {m: records(root / "evaluation" / f"{m}.jsonl") for m in methods}
    selection = json.loads((root / "evaluation/selection.json").read_text())
    with (root / "summary.csv").open() as stream:
        for row in csv.DictReader(stream):
            subset = [r for r in data[row["method"]] if r["split"] == row["split"]]
            assert len(subset) == int(row["episodes"])
            assert len({r["problem_id"] for r in subset}) == int(row["problems"])
            assert {r["problem_id"] for r in subset} == set(selection[row["split"]])
            assert len({(r["problem_id"], r["seed"]) for r in subset}) == len(subset)
            assert sum(r["success"] for r in subset) == int(row["success_count"])
            assert all(r["certificate_rechecked"] for r in subset)
            for key in [
                "success",
                "residual_area",
                "actions",
                "incorrect_stop",
                "cycle",
                "invalid_action_rate",
                "max_residual",
                "input_tokens",
                "output_tokens",
            ]:
                np.testing.assert_allclose(
                    np.mean([r[key] for r in subset]), float(row[key]), rtol=0, atol=1e-12
                )
    training = json.loads((root / "training_summary.json").read_text())
    tasks = []
    for arm in ["baseline", "credit", "process"]:
        logs = records(root / arm / "training.jsonl")
        assert len(logs) == 200
        assert sum(r["grad_norm"] > 0 for r in logs) == training[arm]["nonzero_gradient_updates"]
        for key in [
            "total_turns",
            "matched_turns",
            "later_turns",
            "matched_later_turns",
            "nonzero_later_turns",
            "optimized_action_tokens",
            "input_tokens",
            "output_tokens",
        ]:
            assert sum(r[key] for r in logs) == training[arm][key], (arm, key)
        tasks.append([(r["problem_id"], r["initial_active"], r["level"]) for r in logs])
    assert tasks[0] == tasks[1] == tasks[2]
    metadata = records(root / "evaluation/ood_metadata.jsonl")
    strata = {r["problem_id"]: r["n"] for r in metadata}
    assert set(strata) == set(selection["test_ood"])
    comparisons = json.loads((root / "paired_comparisons.json").read_text())
    for comparison in comparisons:
        first, second = comparison["comparison"].split(" - ")
        a = [r for r in data[first] if r["split"] == comparison["split"]]
        b = [r for r in data[second] if r["split"] == comparison["split"]]
        got = paired_bootstrap(
            a, b, comparison["metric"], strata if comparison["split"] == "test_ood" else None
        )
        for key in ["difference", "ci95"]:
            np.testing.assert_allclose(got[key], comparison[key], rtol=0, atol=1e-12)
    return {
        "evidence_hashes": len(manifest),
        "evaluation_episodes": sum(map(len, data.values())),
        "training_groups": 600,
        "paired_comparisons": len(comparisons),
        "checks_passed": True,
        "scope": "saved aggregates and intervals; no numerical or token-trajectory replay",
    }


def main():
    parser = argparse.ArgumentParser(
        description="Verify the saved evaluation records and paired comparisons."
    )
    parser.add_argument("--root", type=Path, default=Path("reference/step_reward_20261117"))
    args = parser.parse_args()
    print(json.dumps(audit(args.root), indent=2))


if __name__ == "__main__":
    main()
