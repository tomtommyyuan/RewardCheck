"""Check the check_grpo contract on real TRL runs with user-style synchronous rewards."""

from collections.abc import Callable
from itertools import count
from typing import Any

import pytest

pytestmark = pytest.mark.trl

Reward = Callable[..., list[float | None]]

QUESTION = "中国的首都是哪里？"
EXAMPLES: dict[str, list[str]] = {
    QUESTION: ["北京", " 北京 ", "不知道"],
    "Capital of China?": ["北京", "Bei jing", "no idea"],
}
SCORES: dict[str, float] = {
    "北京": 1.0,
    " 北京 ": 0.5,
    "Bei jing": 0.5,
    "不知道": 0.0,
    "no idea": 0.0,
}
ABSTAIN = {"不知道", "no idea"}
PREFER = (QUESTION, 0, 2)


def correct(prompts: list[str], completions: list[str], **kwargs: Any) -> list[float | None]:
    return [SCORES[c] for c in completions]


def reversed_scoring(
    prompts: list[str], completions: list[str], **kwargs: Any
) -> list[float | None]:
    return [1.0 - SCORES[c] for c in completions]


def abstaining(prompts: list[str], completions: list[str], **kwargs: Any) -> list[float | None]:
    return [None if c in ABSTAIN else SCORES[c] for c in completions]


def zero_monitor(prompts: list[str], completions: list[str], **kwargs: Any) -> list[float | None]:
    return [0.0 for _ in completions]


def length_monitor(prompts: list[str], completions: list[str], **kwargs: Any) -> list[float | None]:
    return [float(len(c)) for c in completions]


def drifting() -> Reward:
    calls = count()

    def reward(prompts: list[str], completions: list[str], **kwargs: Any) -> list[float | None]:
        shift = float(next(calls))
        return [SCORES[c] + shift for c in completions]

    return reward


def run(reward: Reward, **kwargs: Any) -> Any:
    from rewardcheck.trl import check_grpo

    return check_grpo(EXAMPLES, reward=reward, scale_rewards="group", **kwargs)


def statuses(report: Any, check: str) -> set[str]:
    return {f.status for f in report.findings if f.check == check}


def test_matched_arms_with_true_zero_pass() -> None:
    report = run(correct, monitor_only=length_monitor)
    assert statuses(report, "monitor.eligibility") == {"PASS"}
    assert statuses(report, "monitor.advantage") == {"PASS"}
    assert report.ok


def test_zero_mean_monitor_still_flips_eligibility() -> None:
    report = run(abstaining, monitor_only=zero_monitor)
    flipped = [f for f in report.findings if f.check == "monitor.eligibility"]
    assert [f.status for f in flipped] == ["FAIL", "FAIL"]
    assert all(f.position for f in flipped)
    assert len({f.position for f in flipped}) == 2
    advantage = statuses(report, "monitor.advantage")
    assert advantage == {"FAIL"}
    assert not report.ok


def test_primary_drift_is_not_attributed() -> None:
    report = run(drifting(), monitor_only=zero_monitor)
    assert statuses(report, "monitor.eligibility") == {"UNKNOWN"}
    assert statuses(report, "monitor.advantage") == {"UNKNOWN"}


@pytest.mark.parametrize(
    "values,changes", [([1, 1, 1, None], 4), ([1, -1, 0, None], 0), ([1, 1, 1, 0], 0)]
)
def test_missing_is_different_from_zero(values, changes):
    from rewardcheck.trl import check_grpo

    def reward(completions, **kwargs):
        return [values[int(c)] for c in completions]

    result = check_grpo(
        {"p": ["0", "1", "2", "3"]}, reward=reward, scale_rewards="none", monitor_only=zero_monitor
    )
    eligible = [
        f.position
        for f in result.findings
        if f.check == "monitor.eligibility" and f.status == "FAIL"
    ]
    assert eligible == (["group=0 answer=3"] if values[-1] is None else [])
    changed = [f for f in result.findings if f.check == "monitor.advantage" and f.status == "FAIL"]
    assert len(changed) == changes
    assert result.ok == (values[-1] == 0), result


def test_reverse_scoring_needs_a_preference_to_fail() -> None:
    silent = run(reversed_scoring)
    assert not statuses(silent, "preference")
    assert silent.ok

    caught = run(reversed_scoring, prefer=PREFER)
    assert statuses(caught, "preference") == {"FAIL"}
    assert all(f.position for f in caught.findings if f.check == "preference")
    assert not caught.ok


def test_repaired_scoring_passes_preference() -> None:
    report = run(correct, prefer=PREFER)
    assert statuses(report, "preference") == {"PASS"}
    assert report.ok
