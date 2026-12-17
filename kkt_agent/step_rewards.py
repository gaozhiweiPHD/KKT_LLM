import json
import math
from collections import defaultdict

import numpy as np

from .rewards import reward

RESIDUALS = ("stationarity", "primal", "dual", "complementarity")


def state_key(env):
    return json.dumps(
        {
            "problem": env.qp.problem_id,
            "active": env.active,
            "step": env.steps,
            "horizon": env.max_steps,
            "tolerance": env.tolerance,
            "error": env.error,
            "visits": sorted((list(k), v) for k, v in env.visits.items()),
        },
        sort_keys=True,
        separators=(",", ":"),
    )


def residual_cost(snapshot, tolerance=1e-5):
    if not 0 < tolerance < 1:
        raise ValueError("invalid tolerance")
    r = snapshot["residuals"]
    if r["success"]:
        return 0.0
    values = [float(r[k]) for k in RESIDUALS]
    if not all(math.isfinite(v) and v >= 0 for v in values):
        return 1.0
    rho = max(values)
    value = (math.log(rho + tolerance) - math.log(tolerance)) / math.log1p(1 / tolerance)
    return float(np.clip(value, 0.0, 1.0))


def padded_costs(history, horizon, tolerance=1e-5):
    length = len(history) - 1
    if not 1 <= length <= horizon:
        raise ValueError("invalid episode length")
    costs = [residual_cost(s, tolerance) for s in history[1:]]
    tail = 0.0 if history[-1]["success"] else costs[-1]
    return costs + [tail] * (horizon - length)


def step_rewards(env, process_weight=0.0, beta=0.5):
    if process_weight < 0:
        raise ValueError("negative process weight")
    merits = [float(s["residuals"]["merit"]) for s in env.history]
    result = np.zeros(env.steps, dtype=float)
    if all(math.isfinite(v) and v >= 0 for v in merits):
        phi = np.log1p(merits)
        result[:] = beta * (phi[:-1] - phi[1:])
    terminal_b = reward(env, "B", beta=beta)
    result[-1] += terminal_b - float(result.sum())
    costs = padded_costs(env.history, env.max_steps, env.tolerance)
    result -= process_weight * np.asarray(costs[: env.steps]) / env.max_steps
    result[-1] -= process_weight * sum(costs[env.steps :]) / env.max_steps
    return result, float(np.mean(costs))


def returns_to_go(rewards):
    return np.cumsum(np.asarray(rewards, dtype=float)[::-1])[::-1]


def matched_advantages(trajectories, rewards, epsilon=1e-4):
    if len(trajectories) != len(rewards):
        raise ValueError("batch mismatch")
    groups = defaultdict(list)
    returns = []
    advantages = [[0.0] * len(run) for run in trajectories]
    for run, (trajectory, step_values) in enumerate(zip(trajectories, rewards)):
        if len(trajectory) != len(step_values):
            raise ValueError("length mismatch")
        future_returns = returns_to_go(step_values)
        if not np.isfinite(future_returns).all():
            raise ValueError("nonfinite returns")
        returns.append(future_returns.tolist())
        for step, turn in enumerate(trajectory):
            if turn.state_key is None:
                raise ValueError("missing state key")
            groups[turn.state_key].append((run, step, float(future_returns[step])))
    matched = nonzero = matched_later = nonzero_later = 0
    for group in groups.values():
        if len(group) < 2:
            continue
        values = np.asarray([value for _, _, value in group])
        normalized = (values - values.mean()) / (values.std() + epsilon)
        for (run, step, _), advantage in zip(group, normalized):
            advantages[run][step] = float(advantage)
            matched += 1
            nonzero += int(abs(advantage) > 1e-8)
            matched_later += int(step > 0)
            nonzero_later += int(step > 0 and abs(advantage) > 1e-8)
    total = sum(map(len, trajectories))
    later = total - len(trajectories)
    metrics = {
        "state_groups": len(groups),
        "total_turns": total,
        "matched_turns": matched,
        "nonzero_advantage_turns": nonzero,
        "matched_coverage": matched / max(1, total),
        "later_turns": later,
        "matched_later_turns": matched_later,
        "nonzero_later_turns": nonzero_later,
        "later_matched_coverage": matched_later / max(1, later),
    }
    return advantages, returns, metrics


def score_group(envs, trajectories, base_rewards, cfg):
    weight = cfg["process_weight"]
    rewards, areas = zip(*(step_rewards(env, weight) for env in envs))
    totals = np.array([steps.sum() for steps in rewards])
    np.testing.assert_allclose(totals, base_rewards - weight * np.asarray(areas), atol=1e-12)
    advantages, returns, coverage = matched_advantages(trajectories, rewards)
    if cfg["arm"] == "baseline":
        totals, advantages = base_rewards, None
    return totals, advantages, rewards, returns, areas, coverage
