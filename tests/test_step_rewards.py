from types import SimpleNamespace
import math
import numpy as np
import pytest
import torch
from kkt_agent.step_rewards import (
    step_rewards,
    padded_costs,
    residual_cost,
    matched_advantages,
    score_group,
    state_key,
)
from kkt_agent.rewards import reward
from kkt_agent.grpo import Turn
import kkt_agent.grpo as grpo


def env_from_merits(merits, horizon=None, success=False):
    history = []
    for i, v in enumerate(merits):
        verified = math.isfinite(v) and v <= 1e-5
        r = dict(
            stationarity=0.0, primal=v, dual=0.0, complementarity=0.0, merit=v, success=verified
        )
        history.append(dict(residuals=r, success=success and i == len(merits) - 1))
    return SimpleNamespace(
        history=history,
        steps=len(merits) - 1,
        max_steps=horizon or len(merits) - 1,
        tolerance=1e-5,
        initial_merit=merits[0],
        certificate=SimpleNamespace(merit=merits[-1]),
        success=success,
    )


@pytest.mark.parametrize(
    "merits,success",
    [
        ([1.0, 0.3, 0.0], True),
        ([1.0, 100.0, 0.5], False),
        ([1000.0, 0.0], True),
        ([0.01, 1000.0], False),
        ([1.0, float("inf")], False),
    ],
)
def test_exact_legacy_return(merits, success):
    env = env_from_merits(merits, success=success)
    rs, area = step_rewards(env)
    assert np.isfinite(rs).all()
    assert rs.sum() == pytest.approx(reward(env, "B"), abs=1e-12)
    penalized, _ = step_rewards(env, 0.1)
    assert penalized.sum() == pytest.approx(reward(env, "B") - 0.1 * area, abs=1e-12)


def test_signed_rewards_prevent_positive_cycle():
    rs, _ = step_rewards(env_from_merits([1.0, 0.1, 1.0]))
    assert rs[0] > 0 and rs[1] < 0 and rs.sum() == pytest.approx(0.0)


def test_failure_padding_and_success_tail():
    short = env_from_merits([1.0, 1.0], horizon=4)
    long = env_from_merits([1.0, 1.0, 1.0, 1.0, 1.0], horizon=4)
    assert step_rewards(short, 0.1)[1] == step_rewards(long, 0.1)[1]
    assert step_rewards(short, 0.1)[0].sum() == pytest.approx(step_rewards(long, 0.1)[0].sum())
    successful = env_from_merits([1.0, 0.0], horizon=4, success=True)
    assert padded_costs(successful.history, 4) == [0.0, 0.0, 0.0, 0.0]


def test_early_improvement_preferred_at_equal_endpoint():
    fast = env_from_merits([1.0, 0.001, 0.001, 0.0], horizon=4, success=True)
    slow = env_from_merits([1.0, 1.0, 1.0, 0.0], horizon=4, success=True)
    assert reward(fast, "B") == reward(slow, "B")
    assert step_rewards(fast, 0.1)[0].sum() > step_rewards(slow, 0.1)[0].sum()


def test_cost_is_bounded_and_nonfinite_is_worst():
    for value in [0.0, 1e-6, 0.01, 1.0, 100.0, float("inf")]:
        cost = residual_cost(env_from_merits([value, value]).history[-1])
        assert 0 <= cost <= 1
    assert residual_cost(env_from_merits([1.0, float("inf")]).history[-1]) == 1.0


def turn(key):
    return Turn([99], [0], torch.tensor([0.0]), [0.0], key)


def test_returns_group_by_state_not_only_time():
    trajectories = [
        [turn("root"), turn("shared"), turn("unique")],
        [turn("root"), turn("shared")],
        [turn("root"), turn("different")],
    ]
    rs = [[0.1, 0.2, 0.7], [0.1, 0.1], [0.1, 0.3]]
    adv, rtg, metrics = matched_advantages(trajectories, rs)
    np.testing.assert_allclose(rtg[0], [1.0, 0.9, 0.7])
    assert adv[0][0] > adv[2][0] > adv[1][0]
    assert adv[0][1] > 0 and adv[1][1] < 0
    assert adv[0][2] == adv[2][1] == 0
    assert metrics["matched_later_turns"] == 2


def test_key_includes_cycle_history_time_error():
    e = SimpleNamespace(
        qp=SimpleNamespace(problem_id="q"),
        active=[1],
        steps=1,
        max_steps=20,
        tolerance=1e-5,
        error="",
        visits={(1,): 1},
    )
    initial = state_key(e)
    e.visits[(1,)] = 2
    assert state_key(e) != initial
    e.visits[(1,)] = 1
    e.steps = 2
    assert state_key(e) != initial
    e.steps = 1
    e.error = "duplicate ADD"
    assert state_key(e) != initial


def test_per_turn_gradient_can_differ_within_one_trajectory(monkeypatch):
    model = torch.nn.Linear(1, 2, bias=False)
    with torch.no_grad():
        model.weight.zero_()

    def logps(model, turns, temperature):
        lp = model(torch.ones(1, 1)).log_softmax(-1)[0]
        return [lp[torch.tensor(t.completion_ids)] for t in turns]

    monkeypatch.setattr(grpo, "token_logprobs_batch", logps)
    ts = [Turn([99], [a], torch.tensor([-math.log(2)]), [-math.log(2)]) for a in [0, 1]]
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    row = grpo.grpo_update(
        model,
        optimizer,
        scaler,
        [ts],
        np.array([0.0]),
        temperature=1.0,
        turn_advantages=[[1.0, -1.0]],
    )
    assert model.weight[0] > model.weight[1]
    assert row["grad_norm"] > 0


@pytest.mark.parametrize("arm,weight", [("baseline", 0.0), ("credit", 0.0), ("process", 0.1)])
def test_credit_assignment(arm, weight):
    envs = [
        env_from_merits([1.0, error, 0.0], horizon=4, success=True)
        for error in (0.1, 0.2, 0.4, 0.8)
    ]
    trajectories = [
        [SimpleNamespace(state_key="root"), SimpleNamespace(state_key=str(i))]
        for i in range(len(envs))
    ]
    base = np.array([reward(env, "B") for env in envs])
    cfg = {"arm": arm, "process_weight": weight}

    totals, advantages, _, returns, areas, _ = score_group(envs, trajectories, base, cfg)
    np.testing.assert_allclose(totals, base - weight * np.asarray(areas))
    np.testing.assert_allclose([run[0] for run in returns], totals)
    if arm == "baseline":
        assert advantages is None
    else:
        assert all(run[1] == 0 for run in advantages)
        if arm == "process":
            assert totals[0] > totals[-1]
            assert advantages[0][0] > 0 > advantages[-1][0]
        else:
            np.testing.assert_allclose([run[0] for run in advantages], 0, atol=1e-10)
