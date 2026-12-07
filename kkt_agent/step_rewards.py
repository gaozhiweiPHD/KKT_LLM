"""Residual rewards and state-matched Monte Carlo credit assignment."""
from collections import defaultdict
import json
import math
import numpy as np
from .rewards import reward

RESIDUALS = ("stationarity", "primal", "dual", "complementarity")

def state_key(env):
    """Include cycle counters: identical active sets alone are not equal states."""
    return json.dumps({"problem": env.qp.problem_id, "active": env.active,
                      "step": env.steps, "horizon": env.max_steps,
                      "tolerance": env.tolerance, "error": env.error,
                      "visits": sorted((list(k), v) for k, v in env.visits.items())},
                     sort_keys=True, separators=(",", ":"))

def residual_cost(snapshot, tolerance=1e-5):
    """Bounded log residual relative to certificate tolerance, in [0,1]."""
    if not 0 < tolerance < 1: raise ValueError("invalid tolerance")
    r = snapshot["residuals"]
    if r["success"]: return 0.
    values = [float(r[k]) for k in RESIDUALS]
    if not all(math.isfinite(v) and v >= 0 for v in values): return 1.
    rho = max(values)
    value = (math.log(rho + tolerance)-math.log(tolerance))/math.log1p(1/tolerance)
    return float(np.clip(value, 0., 1.))

def padded_costs(history, horizon, tolerance=1e-5):
    """Failure retains final cost; successful STOP is absorbing zero."""
    length = len(history)-1
    if not 1 <= length <= horizon: raise ValueError("invalid episode length")
    costs = [residual_cost(s, tolerance) for s in history[1:]]
    tail = 0. if history[-1]["success"] else costs[-1]
    return costs + [tail]*(horizon-length)

def step_rewards(env, process_weight=0., beta=.5):
    """Sum to legacy B minus weight times fixed-horizon residual area.

    Signed potential differences are not individually clipped. The last reward
    adds success and corrects for the original global clip. Nonfinite merits
    fall back to terminal-only B. Padding prevents avoiding cost by early STOP.
    """
    if process_weight < 0: raise ValueError("negative process weight")
    merits = [float(s["residuals"]["merit"]) for s in env.history]
    result = np.zeros(env.steps, dtype=float)
    if all(math.isfinite(v) and v >= 0 for v in merits):
        phi = np.log1p(merits)
        result[:] = beta*(phi[:-1]-phi[1:])
    terminal_b = reward(env, "B", beta=beta)
    result[-1] += terminal_b-float(result.sum())
    costs = padded_costs(env.history, env.max_steps, env.tolerance)
    result -= process_weight*np.asarray(costs[:env.steps])/env.max_steps
    result[-1] -= process_weight*sum(costs[env.steps:])/env.max_steps
    return result, float(np.mean(costs))

def returns_to_go(rewards):
    return np.cumsum(np.asarray(rewards, dtype=float)[::-1])[::-1]

def matched_advantages(trajectories, rewards, epsilon=1e-4):
    """Compare future returns at equal states; singleton advantages are zero."""
    if len(trajectories) != len(rewards): raise ValueError("batch mismatch")
    groups = defaultdict(list)
    returns = []
    result = [[0.]*len(t) for t in trajectories]
    for i, (trajectory, rs) in enumerate(zip(trajectories, rewards)):
        if len(trajectory) != len(rs): raise ValueError("length mismatch")
        gs = returns_to_go(rs)
        if not np.isfinite(gs).all(): raise ValueError("nonfinite returns")
        returns.append(gs.tolist())
        for t, turn in enumerate(trajectory):
            if turn.state_key is None: raise ValueError("missing state key")
            groups[turn.state_key].append((i, t, float(gs[t])))
    matched = nonzero = matched_later = nonzero_later = 0
    for group in groups.values():
        if len(group) < 2: continue
        values = np.asarray([r for _, _, r in group])
        adv = (values-values.mean())/(values.std()+epsilon)
        for (i, t, _), a in zip(group, adv):
            result[i][t] = float(a)
            matched += 1; nonzero += int(abs(a)>1e-8)
            matched_later += int(t>0); nonzero_later += int(t>0 and abs(a)>1e-8)
    total = sum(map(len, trajectories)); later = total-len(trajectories)
    metrics = {"state_groups": len(groups), "total_turns": total,
               "matched_turns": matched, "nonzero_advantage_turns": nonzero,
               "matched_coverage": matched/max(1,total),
               "later_turns": later, "matched_later_turns": matched_later,
               "nonzero_later_turns": nonzero_later,
               "later_matched_coverage": matched_later/max(1,later)}
    return result, returns, metrics
