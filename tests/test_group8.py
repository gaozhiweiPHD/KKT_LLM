import copy
import math
import numpy as np
import pytest
import torch
import kkt_agent.grpo as grpo
from kkt_agent.grpo import Turn
from kkt_agent.step_rewards import matched_advantages


def fixture_group():
    seqs = [[0], [1, 1], [0, 1, 0], [1]]
    trajectories = []
    for seq in seqs:
        trajectories.append(
            [
                Turn(
                    [99],
                    [action],
                    torch.tensor([-math.log(2)]),
                    [-math.log(2)],
                    "root" if t == 0 else f"later-{t}",
                )
                for t, action in enumerate(seq)
            ]
        )
    return trajectories


def update(monkeypatch, group, rewards, credit=None, microbatch=4):
    model = torch.nn.Linear(1, 2, bias=False)
    with torch.no_grad():
        model.weight.zero_()

    def logps(model, turns, temperature):
        lp = model(torch.ones(1, 1)).log_softmax(-1)[0]
        return [lp[torch.tensor(t.completion_ids)] for t in turns]

    monkeypatch.setattr(grpo, "token_logprobs_batch", logps)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    result = grpo.grpo_update(
        model,
        opt,
        scaler,
        group,
        np.array(rewards),
        temperature=1.0,
        turn_advantages=credit,
        microbatch_size=microbatch,
    )
    return model.weight.detach().clone(), result


@pytest.mark.parametrize("credit", [False, True])
def test_duplicating_four_trajectories_to_eight_preserves_scaling(monkeypatch, credit):
    group = fixture_group()
    rs = [[0.3], [0.1, 0.1], [0.1, 0.1, 0.6], [0.9]]
    rewards = [sum(r) for r in rs]
    ads = matched_advantages(group, rs)[0] if credit else None
    w4, _ = update(monkeypatch, group, rewards, ads)
    w8, _ = update(
        monkeypatch, group + copy.deepcopy(group), rewards * 2, None if ads is None else ads * 2
    )
    torch.testing.assert_close(w4, w8, atol=1e-8, rtol=1e-6)


def test_eight_trajectory_credit_grouping_matches_duplication():
    group = fixture_group()
    rs = [[0.3], [0.1, 0.1], [0.1, 0.1, 0.6], [0.9]]
    a4, _, m4 = matched_advantages(group, rs)
    a8, _, m8 = matched_advantages(group + copy.deepcopy(group), rs * 2)
    for i in range(8):
        np.testing.assert_allclose(a8[i], a4[i % 4], atol=1e-12)
    assert m8["total_turns"] == 2 * m4["total_turns"]


@pytest.mark.parametrize("microbatch", [1, 8])
def test_eight_trajectory_gradient_aggregation_is_microbatch_invariant(monkeypatch, microbatch):
    group = fixture_group() * 2
    rewards = [0.3, 0.2, 0.8, 0.9] * 2
    expected, _ = update(monkeypatch, group, rewards, microbatch=4)
    actual, _ = update(monkeypatch, group, rewards, microbatch=microbatch)
    torch.testing.assert_close(actual, expected, atol=1e-8, rtol=1e-6)


def test_group_eight_equal_rewards_have_zero_group_gradient(monkeypatch):
    w, row = update(monkeypatch, fixture_group() * 2, [1.0] * 8)
    torch.testing.assert_close(w, torch.zeros_like(w))
    assert row["grad_norm"] == 0
