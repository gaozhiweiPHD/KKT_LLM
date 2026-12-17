import argparse
from itertools import groupby
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from kkt_agent.io import read_jsonl, dump_json
from kkt_agent.grpo import advantages
from kkt_agent.step_rewards import step_rewards, matched_advantages


def audit_arm(root, arm):
    log = list(read_jsonl(root / arm / "training.jsonl"))
    assert len(log) == 200
    n = 0
    reward_error = adv_error = 0.0
    for step, group in groupby(read_jsonl(root / arm / "rollouts.jsonl"), key=lambda r: r["step"]):
        rows = list(group)
        assert [r["group_member"] for r in rows] == list(range(4))
        record = log[step - 1]
        rs = []
        trajectories = []
        for i, r in enumerate(rows):
            e = SimpleNamespace(
                history=r["history"],
                steps=len(r["history"]) - 1,
                max_steps=record["horizon"],
                tolerance=1e-5,
                success=r["record"]["success"],
                initial_merit=r["history"][0]["residuals"]["merit"],
                certificate=SimpleNamespace(merit=r["history"][-1]["residuals"]["merit"]),
            )
            rewards, area = step_rewards(e, 0.1 if arm == "process" else 0.0)
            np.testing.assert_allclose(rewards, r["step_rewards"], atol=1e-12, rtol=0.0)
            np.testing.assert_allclose(area, record["residual_areas"][i], atol=1e-12, rtol=0.0)
            error = abs(float(rewards.sum()) - record["rewards"][i])
            assert error < 1e-12
            reward_error = max(reward_error, error)
            rs.append(rewards)
            trajectories.append(
                [SimpleNamespace(state_key=t["state_key"]) for t in r["token_turns"]]
            )
        computed, rtg, coverage = matched_advantages(trajectories, rs)
        if arm == "baseline":
            computed = [
                [float(a)] * len(t) for t, a in zip(trajectories, advantages(record["rewards"]))
            ]
        for i, r in enumerate(rows):
            np.testing.assert_allclose(rtg[i], r["returns_to_go"], atol=1e-12, rtol=0.0)
            np.testing.assert_allclose(computed[i], r["advantages"], atol=1e-10, rtol=0.0)
            np.testing.assert_allclose(
                r["advantages"], record["turn_advantages"][i], atol=0.0, rtol=0.0
            )
            adv_error = max(
                adv_error, float(np.max(np.abs(np.asarray(computed[i]) - r["advantages"])))
            )
            n += 1
        for key, value in coverage.items():
            assert value == record[key]
    assert n == 800
    result = {
        "arm": arm,
        "trajectories_rechecked": n,
        "max_return_error": reward_error,
        "max_advantage_error": adv_error,
        "checks_passed": True,
    }
    dump_json(root / (arm + "_trajectory_audit.json"), result)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="results/step_reward_20261117")
    p.add_argument("--arms", nargs="+", default=["baseline", "credit", "process"])
    a = p.parse_args()
    for arm in a.arms:
        print(audit_arm(Path(a.root), arm), flush=True)


if __name__ == "__main__":
    main()
