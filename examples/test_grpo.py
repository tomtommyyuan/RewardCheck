"""Run with python -m pytest -q -s examples/test_grpo.py."""

from rewardcheck.trl import check_grpo

examples = {"2 + 2 = ?": ["4", " 04\n", "3", "unsure"]}


def reward(completions, **kwargs):
    return [float(int(c) == 4) if c.strip().isdigit() else None for c in completions]


def format_metric(completions, **kwargs):
    return [float(c.isdigit()) for c in completions]


def fixed_metric(completions, **kwargs):
    # Leave out rows for which the primary grader abstains.
    return [float(c.isdigit()) if c.strip().isdigit() else None for c in completions]


def test_monitor():
    broken = check_grpo(examples, reward=reward, scale_rewards="group", monitor_only=format_metric)
    print(broken)
    assert broken.status == "FAIL"
    assert any(
        f.check == "monitor.eligibility" and f.position == "group=0 answer=3"
        for f in broken.findings
    )

    for batch in (examples, {"What is two plus two?": ["?", "3", "4", "004"]}):
        fixed = check_grpo(batch, reward=reward, scale_rewards="group", monitor_only=fixed_metric)
        print(fixed)
        assert fixed.ok, fixed
