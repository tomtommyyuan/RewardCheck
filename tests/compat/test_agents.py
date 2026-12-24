"""Advantage code of three agent-training repositories, taken from pinned source checkouts.

ART_DIR, TINKER_COOKBOOK_DIR and AREAL_DIR point at the checkouts. Only the named
definitions are run, the packages around them need inference servers and API clients.
"""

import ast
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from rewardcheck.grpo import check_arrays

pytestmark = pytest.mark.compat
GROUPS, SIZE = 5, 6


def lift(tree, path, name, **scope):
    """One top-level function or class of an upstream source file."""
    source = Path(os.environ[tree]) / path
    for node in ast.parse(source.read_text()).body:
        if isinstance(node, ast.FunctionDef | ast.ClassDef) and node.name == name:
            exec(compile(ast.Module([node], []), str(source), "exec"), scope)  # noqa: S102
    return scope[name]


def trajectories():
    """Scores of five groups of six trajectories. One group scored the same everywhere."""
    import torch

    gen = torch.Generator().manual_seed(6)
    rows = [(torch.rand(SIZE, generator=gen) * 3 - 1).tolist() for _ in range(GROUPS)]
    rows[2] = [0.4] * SIZE
    return rows, [r for row in rows for r in row], [g for g in range(GROUPS) for _ in range(SIZE)]


@pytest.mark.parametrize("normalize", [True, False])
def test_art(normalize):
    import torch

    compute = lift("ART_DIR", "src/art/tinker_native/data.py", "compute_advantages", torch=torch)
    rows, rewards, ids = trajectories()
    stored = [a for row in rows for a in compute(row, normalize)]
    said = {"rewards": rewards, "advantages": stored, "groups": ids, "source": "ART"}
    rule = {"scale": "group", "eps": 0.0, "ddof": 0} if normalize else {"scale": "none", "eps": 0}
    report = check_arrays(**said, **rule)
    assert report.ok and "4 groups tell samples apart" in str(report), report
    as_trl = check_arrays(**said, scale="group", eps=1e-4)
    assert as_trl.status == "FAIL"
    assert ("ddof=0" if normalize else "scale=none") in as_trl.note


def test_tinker_cookbook():
    import torch

    path = "tinker_cookbook/rl/data_processing.py"
    scope = {"torch": torch, "TrajectoryGroup": object}
    compute = lift("TINKER_COOKBOOK_DIR", path, "compute_advantages", **scope)
    rows, rewards, ids = trajectories()
    groups = [SimpleNamespace(get_total_rewards=lambda row=row: row) for row in rows]
    said = {"rewards": rewards, "advantages": torch.cat(compute(groups)), "groups": ids}
    assert check_arrays(**said, scale="none", eps=0.0, source="Tinker cookbook").ok
    assert check_arrays(**said, scale="group", eps=1e-6).status == "FAIL"


# AReaL's NormConfig (mean_level, mean_leave1out, std_level, std_unbiased) and what it means
AREAL = {
    "group, group, unbiased": (("group", False, "group", True), {"scale": "group", "ddof": 1}),
    "group, group, biased": (("group", False, "group", False), {"scale": "group", "ddof": 0}),
    "group, batch": (("group", False, "batch", True), {"scale": "pooled", "ddof": 1}),
    "group, none": (("group", False, None, True), {"scale": "none"}),
    "leave one out, none": (("group", True, None, True), {"baseline": "leave_one_out"}),
    "batch, batch": (("batch", False, "batch", True), {"scale": "group", "groups": 30}),
}


def areal(levels, rewards, **more):
    import numpy
    import torch
    import torch.distributed as dist

    scope = {"torch": torch, "dist": dist, "np": numpy, "NormConfig": object}
    normalization = lift("AREAL_DIR", "areal/utils/data.py", "Normalization", **scope)
    names = ("mean_level", "mean_leave1out", "std_level", "std_unbiased")
    config = SimpleNamespace(**dict(zip(names, levels, strict=True)), group_size=SIZE, eps=1e-5)
    return normalization(config)(torch.tensor(rewards), **more)


@pytest.mark.parametrize("name", AREAL)
def test_areal_normalization(name):
    levels, rule = AREAL[name]
    _, rewards, ids = trajectories()
    said = {"rewards": rewards, "advantages": areal(levels, rewards), "groups": ids}
    said |= {"scale": "none", "eps": 1e-5 if levels[2] else 0.0, "source": "AReaL"}
    report = check_arrays(**{**said, **rule})
    assert report.ok, report
    if name == "group, batch":  # not the plain batch deviation that TRL divides by
        plain = check_arrays(**{**said, "scale": "batch"})
        assert plain.status == "FAIL" and "scale=pooled" in plain.note


def test_areal_groups_of_different_sizes():
    sizes = [6, 1, 7, 4, 12]
    _, rewards, _ = trajectories()
    stored = areal(("group", False, "group", True), rewards, group_sizes=sizes)
    ids = [group for group, size in enumerate(sizes) for _ in range(size)]
    said = {"rewards": rewards, "advantages": stored, "scale": "group", "eps": 1e-5}
    report = check_arrays(**said, groups=ids, source="AReaL")
    assert report.ok and "30 advantages match" in str(report), report
    assert check_arrays(**said, groups=SIZE).status == "FAIL"  # fixed blocks of six are not it
