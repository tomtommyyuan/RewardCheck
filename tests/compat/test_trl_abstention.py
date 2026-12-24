"""TRL up to 1.5.1 scores a row without any score as zero. Later releases leave the row out.

A scorer that abstains with None then pulls the baseline of its group down. The check has to
fail and say why, on a release it was never fitted to.
"""

import pytest

pytestmark = pytest.mark.compat
ANSWERS = {"p": ["0", "1", "2", "3"]}


def scorer(values):
    def reward(completions, **kwargs):
        return [values[int(text)] for text in completions]

    return reward


@pytest.mark.parametrize("scale", ["none", "group"])
def test_an_abstention_counted_as_zero_fails_and_is_named(scale):
    from rewardcheck.trl import check_grpo

    report = check_grpo(ANSWERS, reward=scorer([1, 1, 0, None]), scale_rewards=scale)
    assert report.status == "FAIL", report
    assert "counts as zero" in report.note
    assert "release outside the tested set" in report.boundary
    last = [f for f in report.findings if f.position == "group=0 answer=3"]
    assert [f.reason for f in last] == ["row without any score must have zero advantage"]


@pytest.mark.parametrize("scale", ["none", "group", "batch"])
def test_without_an_abstention_the_same_release_passes(scale):
    from rewardcheck.trl import check_grpo

    report = check_grpo(ANSWERS, reward=scorer([1, 1, 0, 0.5]), scale_rewards=scale)
    assert report.ok and "release outside the tested set" in report.boundary, report
