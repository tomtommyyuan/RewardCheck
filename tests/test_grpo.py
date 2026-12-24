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
    assert judge(scores, [-x, 0, 0, x], "batch").ok  # one group is the whole batch
    assert judge(scores, [-1, 0, 0, 1], "median").status == "UNKNOWN"
    assert judge([1, 0, 0], [2 / 3, -1 / 3, -1 / 3]).ok
    assert judge([1, 2, 3], [-1, 0, 1]).ok
    assert judge([1, 4, 4], [-2, 1, 1]).ok
    assert judge(
        [1e-6, -1e-6],
        [1e-6 / (math.sqrt(2) * 1e-6 + 1e-4), -1e-6 / (math.sqrt(2) * 1e-6 + 1e-4)],
        "group",
    ).ok


def test_a_trainer_that_counts_an_abstention_as_zero_is_named():
    scores = [1, 1, 0, None]
    counted = judge(scores, [0.5, 0.5, -0.5, -0.5])  # TRL 1.5.1 and older feed this to the loss
    assert counted.status == "FAIL" and "counts as zero" in counted.note
    assert "counts as zero" in str(counted)
    assert judge(scores, [1 / 3, 1 / 3, -2 / 3, 0]).note == ""
    assert judge(scores, [0.5, 0.5, -0.5, 0.5]).note == ""  # no reading explains this one
    assert judge([1, 1, 0, 0], [0.5, 0.5, 0.5, -0.5]).note == ""  # nothing abstained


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


def test_batch_scale_divides_every_group_by_the_spread_of_all_scores():
    groups = {"p": ["a", "b"], "q": ["c", "d"]}
    keys = [(prompt, answer) for prompt, answers in groups.items() for answer in answers]
    scores = [0.0, 1.0, 0.0, 9.0]
    wide = math.sqrt(sum((s - 2.5) ** 2 for s in scores) / 3) + 1e-4
    narrow = [math.sqrt(0.5) + 1e-4, 9 * math.sqrt(0.5) + 1e-4]

    def said(advantages, scale):
        rows = list(zip(keys, scores, strict=True))
        arm = Capture(rows, None, list(zip(keys, advantages, strict=True)), "s")
        return assess(groups, arm, scale_rewards=scale)

    by_batch = [-0.5 / wide, 0.5 / wide, -4.5 / wide, 4.5 / wide]
    by_group = [-0.5 / narrow[0], 0.5 / narrow[0], -4.5 / narrow[1], 4.5 / narrow[1]]
    assert said(by_batch, "batch").ok and said(by_group, "group").ok
    assert said(by_group, "batch").status == "FAIL" and said(by_batch, "group").status == "FAIL"
