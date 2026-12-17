import argparse
import json
from pathlib import Path
from statistics import mean

REFERENCE = Path(__file__).resolve().parents[1] / "reference" / "step_reward_20261117"
METHODS = {
    "sft": "SFT",
    "baseline": "GRPO",
    "credit": "Credit",
    "process": "Process",
    "greedy": "Greedy",
}
SPLITS = ("test_id", "test_ood")


def summarize(path, selection, seeds):
    rows = {split: {} for split in SPLITS}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            split = row["split"]
            key = (row["problem_id"], row["seed"])
            if split not in rows or key in rows[split]:
                raise ValueError(f"{path.name} contains an unexpected or duplicate run {key}")
            if row["certificate_rechecked"] is not True:
                raise ValueError(f"{path.name} contains unverified run {key}")
            if not isinstance(row["success"], bool) or not 0 <= row["residual_area"] <= 1:
                raise ValueError(f"{path.name} contains invalid metrics for {key}")
            rows[split][key] = row

    scores = []
    for split, runs in rows.items():
        ids = selection[split]
        expected = {(pid, seed) for pid in ids for seed in seeds}
        if not ids or len(set(ids)) != len(ids) or runs.keys() != expected:
            raise ValueError(f"{path.name} does not match the {split} problems and seeds")
        success = 100 * mean(r["success"] for r in runs.values())
        area = mean(r["residual_area"] for r in runs.values())
        scores.append((success, area))
    return scores


def print_results(root):
    folder = root / "evaluation"
    selection = json.loads((folder / "selection.json").read_text())
    table = []
    for method, name in METHODS.items():
        seeds = (0,) if method == "greedy" else (11, 22)
        (id_rate, id_area), (ood_rate, ood_area) = summarize(
            folder / f"{method}.jsonl", selection, seeds
        )
        table.append(f"{name:8} {id_rate:8.2f} {ood_rate:8.2f}  {id_area:8.4f} {ood_area:9.4f}")
    print("             Success (%)       Residual area")
    print("Method         ID      OOD        ID       OOD")
    print(*table, sep="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare success rates and KKT residual areas.")
    parser.add_argument(
        "--root", type=Path, default=REFERENCE, help="Run directory containing evaluation/"
    )
    print_results(parser.parse_args().root)
