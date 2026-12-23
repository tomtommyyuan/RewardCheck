import math

import pytest

from rewardcheck.grpo import Capture, assess


def judge(scores, advantages, scale="none", **kwargs):
    texts = [str(i) for i in range(len(scores))]
    keys = [("p", text) for text in texts]
    arm = Capture(
        list(zip(keys, scores, strict=True)),
        None,
        list(zip(keys[: len(advantages)], advantages, strict=True)),
        "seed",
    )
    return assess({"p": texts}, arm, scale_rewards=scale, **kwargs)


def test_scale_and_missing():
    scores = [0, 1, None, 2]
    assert judge(scores, [-1, 0, 0, 1]).ok
    x = 1 / 1.0001
    assert judge(scores, [-x, 0, 0, x], "group").ok
    assert judge(scores, [-1, 0, 0, 1], "group").status == "FAIL"
    assert judge(scores, [-1, 0, 0, 1], "batch").status == "UNKNOWN"
    assert judge([1, 0, 0], [2 / 3, -1 / 3, -1 / 3]).ok
    assert judge([1, 2, 3], [-1, 0, 1]).ok
    assert judge([1, 4, 4], [-2, 1, 1]).ok
    assert judge(
        [1e-6, -1e-6],
        [1e-6 / (math.sqrt(2) * 1e-6 + 1e-4), -1e-6 / (math.sqrt(2) * 1e-6 + 1e-4)],
        "group",
    ).ok


@pytest.mark.parametrize("scores", [[None, None], [1, None], [0, 0], [1.0, 1.0000001]])
def test_no_evidence(scores):
    assert judge(scores, [0, 0]).status == "UNKNOWN"
    assert judge([None, None], [0, 1]).status == "FAIL"


def test_missing_and_nonfinite():
    assert judge([0, 1], [-0.5]).status == "FAIL"
    assert judge([0, 1], [-0.5, float("nan")]).status == "ERROR"
    assert judge([0, float("inf")], [0, 0]).status == "ERROR"
    assert judge([1, 1.0000001], [-0.00049, 0.00049], "group").status == "UNKNOWN"


@pytest.mark.parametrize(
    "pair,status",
    [([1, 1], "FAIL"), ([1, 1.00000001], "UNKNOWN"), ([1, None], "UNKNOWN"), ([0, 1], "FAIL")],
)
def test_preference_needs_observable_difference(pair, status):
    report = judge(pair, [0, 0], prefer=("p", 0, 1))
    assert [f.status for f in report.findings if f.check == "preference"] == [status]
