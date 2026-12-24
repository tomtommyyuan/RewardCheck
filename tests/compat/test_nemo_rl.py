"""NeMo RL's GRPO estimator and per-prompt statistics from a pinned source checkout.

Load only the estimator classes and their Torch helper. Training orchestration and
configuration validation are outside this test.
"""

from __future__ import annotations

import ast
import os
from abc import ABC, abstractmethod
from pathlib import Path
from types import SimpleNamespace

import pytest

from rewardcheck.grpo import check_arrays

pytestmark = pytest.mark.compat


@pytest.fixture(scope="module")
def estimator():
    import torch

    root = Path(os.environ["NEMO_RL_DIR"]) / "nemo_rl" / "algorithms"
    scope = {"torch": torch, "ABC": ABC, "abstractmethod": abstractmethod}
    for path, names in (
        ("utils.py", ("calculate_baseline_and_std_per_prompt",)),
        ("advantage_estimator.py", ("AdvantageEstimator", "GRPOAdvantageEstimator")),
    ):
        source = root / path
        definitions = [
            node
            for node in ast.parse(source.read_text()).body
            if isinstance(node, ast.FunctionDef | ast.ClassDef) and node.name in names
        ]
        exec(compile(ast.Module(definitions, []), str(source), "exec"), scope)  # noqa: S102
    return scope["GRPOAdvantageEstimator"]


@pytest.fixture
def batch():
    import torch

    ids = torch.tensor([11, 5] * 4)[:, None]
    rewards = torch.tensor([0.0, 1.0, 2.0, 0.0, 4.0, 4.0, 1.0, 2.0])
    mask = torch.arange(5) < (torch.arange(8)[:, None] % 5 + 1)
    return ids, rewards, mask


def configure(estimator, *, loo=True, normalize=True, full=None):
    config = SimpleNamespace(
        use_leave_one_out_baseline=loo, normalize_rewards=normalize, full_group_std=full
    )
    return estimator(config, loss_config=None).compute_advantage


@pytest.mark.parametrize(
    ("baseline", "scale"),
    [
        ("mean", "none"),
        ("mean", "group"),
        ("leave_one_out", "none"),
        ("leave_one_out", "group"),
        ("leave_one_out", "leave_one_out"),
    ],
)
def test_late_reward_affects_one_group_and_recomputing_repairs_it(
    estimator, batch, baseline, scale
):
    ids, rewards, mask = batch
    loo, normalize = baseline == "leave_one_out", scale != "none"
    compute = configure(
        estimator, loo=loo, normalize=normalize, full=True if loo and scale == "group" else None
    )
    rule = {
        "groups": ids,
        "mask": mask,
        "baseline": baseline,
        "scale": scale,
        "eps": 1e-6 if normalize else 0.0,
        "source": "NeMo RL",
    }
    stored = compute(ids, rewards, mask)
    report = check_arrays(**rule, rewards=rewards, advantages=stored)
    assert report.ok, report
    rewards[3] += 1
    late = check_arrays(**rule, rewards=rewards, advantages=stored)
    assert [f.position for f in late.findings if f.status == "FAIL"] == [
        f"group=5 sample={i}" for i in (1, 3, 5, 7)
    ]
    repaired = compute(ids, rewards, mask)
    assert check_arrays(**rule, rewards=rewards, advantages=repaired).ok


def test_default_leave_one_out_std_differs_from_full_group_std(estimator, batch):
    ids, rewards, mask = batch
    stored = configure(estimator)(ids, rewards, mask)
    report = check_arrays(
        rewards=rewards,
        advantages=stored,
        groups=ids,
        mask=mask,
        baseline="leave_one_out",
        scale="group",
        eps=1e-6,
    )
    assert report.status == "FAIL" and "scale=leave_one_out" in report.note, report


def test_float32_moments_can_lose_the_variance_of_healthy_scores(estimator):
    import torch

    compute = configure(estimator)
    gen = torch.Generator().manual_seed(8)
    for n in (3, 4, 8, 16):
        ids = torch.zeros(n, 1, dtype=torch.long)
        mask = torch.ones(n, 2)
        for offset in (0, 1, 100):
            statuses = []
            for _ in range(40):
                rewards = torch.rand(n, generator=gen) + offset
                stored = compute(ids, rewards, mask)
                report = check_arrays(
                    rewards=rewards,
                    groups=n,
                    advantages=stored,
                    mask=mask,
                    scale="leave_one_out",
                    baseline="leave_one_out",
                    eps=1e-6,
                )
                assert report.status in ("PASS", "UNKNOWN"), report
                statuses.append(report.status)
            if offset == 0:
                assert statuses.count("PASS") >= 30
            if offset == 100:
                assert "UNKNOWN" in statuses


def test_default_keeps_raw_difference_when_other_scores_are_identical(estimator):
    import torch

    ids = torch.tensor([9, 11, 9, 11, 11])[:, None]
    rewards = torch.tensor([1.0, 8.0, 5.0, 2.0, 2.0])
    mask = torch.tensor([[False, True, True]]).expand(5, -1)
    compute = configure(estimator)
    stored = compute(ids, rewards, mask)
    # Each member of group 9 has one peer. The first member of 11 has two tied peers.
    assert stored[[0, 1, 2], 1].tolist() == [-4.0, 6.0, 4.0]
    rule = {
        "rewards": rewards,
        "groups": ids,
        "mask": mask,
        "baseline": "leave_one_out",
        "scale": "leave_one_out",
        "eps": 1e-6,
    }
    assert check_arrays(**rule, advantages=stored).ok
    broken = stored.clone()
    broken[1] = 0
    report = check_arrays(**rule, advantages=broken)
    assert [f.position for f in report.findings if f.status == "FAIL"] == ["group=11 sample=1"]
    assert check_arrays(**rule, advantages=compute(ids, rewards, mask)).ok
