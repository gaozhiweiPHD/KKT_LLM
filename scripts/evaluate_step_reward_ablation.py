import argparse
import gc
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from kkt_agent.active_set_env import ActiveSetEnv
from kkt_agent.baselines import greedy
from kkt_agent.io import dump_json, load_qps, read_jsonl
from kkt_agent.kkt_verifier import verify
from kkt_agent.step_rewards import RESIDUALS, padded_costs

SPLITS = ("test_id", "test_ood")
METHODS = ("sft", "baseline", "credit", "process", "greedy")
SAMPLING_SEED = 20261117
HORIZON = 20


def prepare(out, count):
    path = out / "selection.json"
    if path.exists():
        selection = json.loads(path.read_text())
        assert all(len(selection[split]) == count for split in SPLITS)
        return selection

    rng = np.random.default_rng(SAMPLING_SEED)
    ids = [q.problem_id for q in load_qps("data/test_id.jsonl")]
    selected_id = rng.choice(ids, count, replace=False).tolist()

    strata = defaultdict(list)
    for row in read_jsonl("data/test_ood.metadata.jsonl"):
        strata[row["n"]].append(row["problem_id"])
    assert len(strata) == 2 and count % 2 == 0
    selected_ood = []
    for size in sorted(strata):
        selected_ood.extend(rng.choice(strata[size], count // 2, replace=False).tolist())

    selection = {
        "test_id": sorted(selected_id),
        "test_ood": sorted(selected_ood),
        "sampling_seed": SAMPLING_SEED,
        "ood_strata": {str(size): len(group) for size, group in strata.items()},
        "source_hashes": {
            split: hashlib.sha256(Path(f"data/{split}.jsonl").read_bytes()).hexdigest()
            for split in SPLITS
        },
    }
    dump_json(path, selection)
    return selection


def finish_record(rec, history, q):
    candidate = history[-1]["candidate"]
    cert = verify(q, np.asarray(candidate["x"]), np.asarray(candidate["lambda"]), 1e-5)
    if cert.success != rec["kkt_candidate"]:
        raise AssertionError("Stored certificate differs from the verified candidate")
    if rec["success"] != (cert.success and rec["reason"] == "kkt_success"):
        raise AssertionError("Success requires both a valid certificate and STOP")
    for key in RESIDUALS:
        np.testing.assert_allclose(getattr(cert, key), rec[key], rtol=1e-9, atol=1e-12)

    rec["certificate_rechecked"] = True
    rec["residual_area"] = float(np.mean(padded_costs(history, HORIZON)))
    rec["max_residual"] = max(rec[key] for key in RESIDUALS)
    rec["first_verified_step"] = next(
        (i for i, state in enumerate(history) if state["residuals"]["success"]), HORIZON + 1
    )
    return rec


def greedy_results(problems):
    for problem in problems:
        env = ActiveSetEnv(problem)
        while not env.done:
            env.step(greedy(env))
        env.history[-1]["candidate"] = {
            "x": env.solution.x.tolist(),
            "lambda": env.solution.lam.tolist(),
        }
        yield env.record(), env.history


def write_results(results, lookup, rows, traces, start, method, split, seed):
    tags = {"method": method, "split": split, "seed": seed}
    successes = 0
    for completed, (rec, history) in enumerate(results, start=1):
        problem_id = rec["problem_id"]
        rec = finish_record(rec, history, lookup[problem_id])
        rec.update(tags)
        successes += rec["success"]
        print(json.dumps(rec), file=rows, flush=True)
        trace = {**tags, "problem_id": problem_id, "history": history}
        print(json.dumps(trace), file=traces)
        if completed % 32 == 0:
            progress = {
                "evaluation": method,
                "split": split,
                "seed": seed,
                "completed": completed,
                "successes": successes,
                "seconds": time.perf_counter() - start,
            }
            print(json.dumps(progress), flush=True)
    traces.flush()


def evaluate_method(method, problems_by_split, args):
    out = args.root / "evaluation"
    target = out / f"{method}.jsonl"
    trace_path = out / f"{method}_traces.jsonl"
    for path in (target, trace_path, out / f"{method}_runtime.json"):
        if path.exists():
            raise FileExistsError(path)

    start = time.perf_counter()
    if method == "greedy":
        seeds, batch_size = [0], 1
    else:
        import torch

        from kkt_agent.batch_eval import evaluate_batches
        from kkt_agent.llm import QwenPolicy

        adapter = "checkpoints/sft/final" if method == "sft" else str(args.root / method / "final")
        policy = QwenPolicy(adapter=adapter)
        seeds, batch_size = args.seeds, args.batch_size

    with target.open("x") as rows, trace_path.open("x") as traces:
        for split, problems in problems_by_split.items():
            lookup = {q.problem_id: q for q in problems}
            for seed in seeds:
                if method == "greedy":
                    results = greedy_results(problems)
                else:
                    policy.seed(seed)
                    results = evaluate_batches(policy, problems, batch_size)
                write_results(results, lookup, rows, traces, start, method, split, seed)

    runtime = {
        "seconds": time.perf_counter() - start,
        "inference_seeds": seeds,
        "count_per_split": args.count,
        "batch_size": batch_size,
        "certificate_recheck": True,
    }
    dump_json(out / f"{method}_runtime.json", runtime)
    if method != "greedy":
        del policy
        gc.collect()
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("results/step_reward_20261117"))
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 22])
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    args = parser.parse_args()

    out = args.root / "evaluation"
    out.mkdir(parents=True, exist_ok=True)
    selection = prepare(out, args.count)
    if args.prepare_only:
        print(json.dumps(selection), flush=True)
        return

    problems = {}
    for split in SPLITS:
        ids = set(selection[split])
        problems[split] = [q for q in load_qps(f"data/{split}.jsonl") if q.problem_id in ids]
    for method in args.methods:
        evaluate_method(method, problems, args)


if __name__ == "__main__":
    main()
