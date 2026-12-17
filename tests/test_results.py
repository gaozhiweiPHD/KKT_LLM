import json

import pytest

from scripts.results import print_results


@pytest.fixture
def experiment(tmp_path):
    folder = tmp_path / "evaluation"
    folder.mkdir()
    selection = {"test_id": ["a"], "test_ood": ["b"]}
    (folder / "selection.json").write_text(json.dumps(selection))
    for method in ("sft", "baseline", "credit", "process", "greedy"):
        seeds = (0,) if method == "greedy" else (11, 22)
        with (folder / f"{method}.jsonl").open("w") as stream:
            for split, (pid,) in selection.items():
                for seed in seeds:
                    row = {
                        "problem_id": pid,
                        "split": split,
                        "seed": seed,
                        "success": pid == "b" or seed != 22,
                        "residual_area": 0.1 if pid == "b" else (0.4 if seed == 22 else 0.2),
                        "certificate_rechecked": True,
                    }
                    print(json.dumps(row), file=stream)
    return tmp_path


def test_report_table(experiment, capsys):
    print_results(experiment)
    rows = [line.split() for line in capsys.readouterr().out.splitlines()[2:]]
    assert [row[0] for row in rows] == ["SFT", "GRPO", "Credit", "Process", "Greedy"]
    assert rows[1][1:] == ["50.00", "100.00", "0.3000", "0.1000"]
    assert rows[-1][1:] == ["100.00", "100.00", "0.2000", "0.1000"]


@pytest.mark.parametrize("error", ["missing", "duplicate", "unverified", "wrong_seed"])
def test_reject_invalid_runs(experiment, error):
    path = experiment / "evaluation" / "credit.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if error == "missing":
        rows.pop()
    elif error == "duplicate":
        rows[1] = rows[0]
    elif error == "unverified":
        rows[0]["certificate_rechecked"] = False
    else:
        rows[0]["seed"] = 33
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError):
        print_results(experiment)
