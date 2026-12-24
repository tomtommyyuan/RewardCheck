"""Reward functions written the way TRL users write them. Runs on every tested TRL release."""

import asyncio
from importlib.metadata import version

import pytest

pytestmark = pytest.mark.trl

TEXT = {"2 + 2 = ?": ["4", "5", "four", " 4"], "3 * 3 = ?": ["9", "6", "nine", "09"]}
TRUTH = {"2 + 2 = ?": "4", "3 * 3 = ?": "9"}
CHAT = [
    (
        [
            {"role": "system", "content": "Answer with a number."},
            {"role": "user", "content": question},
        ],
        answers,
    )
    for question, answers in TEXT.items()
]


def correct(prompts, completions, **kwargs):
    return [float(c.strip() == TRUTH[p]) for p, c in zip(prompts, completions, strict=True)]


def brevity(completions, **kwargs):
    return [-float(len(c)) for c in completions]


def test_chat_prompts_reach_the_reward_as_messages():
    from rewardcheck.trl import check_grpo

    seen = []

    def reward(prompts, completions, **kwargs):
        seen.append((prompts[0], completions[0]))
        pairs = zip(prompts, completions, strict=True)
        return [float(c[0]["content"].strip() == TRUTH[p[-1]["content"]]) for p, c in pairs]

    report = check_grpo(CHAT, reward=reward, scale_rewards="group", prefer=(CHAT[0][0], 0, 1))
    assert report.ok, report
    prompt, completion = seen[0]
    assert [m["role"] for m in prompt] == ["system", "user"]
    assert [m["role"] for m in completion] == ["assistant"]
    assert f"TRL {version('trl')}" in report.boundary
    reversed_order = check_grpo(
        CHAT, reward=reward, scale_rewards="group", prefer=(CHAT[0][0], 1, 0)
    )
    assert reversed_order.status == "FAIL"
    assert not any(text in str(reversed_order) for text in ("2 + 2", "Answer with", "four"))


def test_dataset_columns_reach_the_reward():
    from rewardcheck.trl import check_grpo

    def reward(completions, ground_truth, **kwargs):
        return [float(c.strip() == g) for c, g in zip(completions, ground_truth, strict=True)]

    columns = {"ground_truth": ["4", "9"]}
    assert check_grpo(TEXT, reward=reward, scale_rewards="none", columns=columns).ok
    missing = check_grpo(TEXT, reward=reward, scale_rewards="none")
    assert missing.status == "ERROR" and "TypeError" in str(missing), missing
    for bad in ({"ground_truth": ["4"]}, {"completion": ["4", "9"]}):
        refused = check_grpo(TEXT, reward=reward, scale_rewards="none", columns=bad)
        assert refused.status == "UNKNOWN" and "columns need" in str(refused)


def test_async_reward_functions_are_awaited():
    from rewardcheck.trl import check_grpo

    async def reward(prompts, completions, **kwargs):
        await asyncio.sleep(0)
        return correct(prompts, completions)

    assert check_grpo(TEXT, reward=reward, scale_rewards="group").ok

    def forgot_async(prompts, completions, **kwargs):
        return reward(prompts, completions)

    report = check_grpo(TEXT, reward=forgot_async, scale_rewards="group")
    assert report.status == "ERROR" and "returned an awaitable" in str(report)


def test_several_weighted_reward_functions():
    from rewardcheck.trl import check_grpo

    both = {"reward": [correct, brevity], "reward_weights": [1.0, 0.25]}
    report = check_grpo(TEXT, scale_rewards="group", prefer=("2 + 2 = ?", 0, 3), **both)
    assert report.ok, report
    assert "2 reward functions weighted [1.0, 0.25]" in report.boundary
    assert check_grpo(TEXT, scale_rewards="none", reward=[correct, brevity]).ok
    short = check_grpo(TEXT, scale_rewards="none", reward=[correct, brevity], reward_weights=[1])
    assert short.status == "UNKNOWN" and "reward_weights" in str(short)


def test_scores_routed_to_the_wrong_weight_fail(monkeypatch):
    import trl

    from rewardcheck.trl import check_grpo

    original = trl.GRPOTrainer._calculate_rewards

    def swapped(self, *args, **kwargs):
        return original(self, *args, **kwargs).flip(1)

    monkeypatch.setattr(trl.GRPOTrainer, "_calculate_rewards", swapped)
    both = {"reward": [correct, brevity], "reward_weights": [1.0, 0.25]}
    report = check_grpo(TEXT, scale_rewards="none", **both)
    assert report.status == "FAIL", report
    assert {f.check for f in report.findings if f.status == "FAIL"} == {"advantage"}


def test_long_texts_are_checked():
    from rewardcheck.trl import check_grpo

    prompt = "Context: " + "lorem ipsum " * 500
    groups = {prompt + "2 + 2 = ?": ["4", "5" * 3000]}
    assert check_grpo(groups, reward=brevity, scale_rewards="group").ok


@pytest.mark.parametrize(
    "scores,words",
    [
        ([True, False, True, False] * 2, "finite numbers or None, got bool"),
        ([1.0, float("nan"), 0.0, 1.0] * 2, "finite numbers or None, got nan"),
        ([[1.0], [0.0], [1.0], [0.0]] * 2, "finite numbers or None, got list"),
        ([1.0, 2.0, 3.0], "returned 3 scores for 8 completions"),
        ("12345678", "one score per completion"),
    ],
)
def test_unusable_scores_are_named(scores, words):
    from rewardcheck.trl import check_grpo

    report = check_grpo(TEXT, reward=lambda **kwargs: scores, scale_rewards="none")
    assert report.status == "ERROR" and words in str(report), report


@pytest.mark.parametrize("kind", ["int", "tensor", "tensor scalars", "numpy", "generator"])
def test_scores_count_like_the_numbers_the_trainer_makes_of_them(kind):
    import numpy as np
    import torch

    from rewardcheck.trl import check_grpo

    def reward(completions, **kwargs):
        right = [len(text) % 2 == 0 for text in completions]
        marks = [float(x) for x in right]
        shapes = {
            "int": [int(x) for x in right],
            "tensor": torch.tensor(marks),
            "tensor scalars": [torch.tensor(x) for x in marks],
            "numpy": np.array(marks, dtype=np.float32),
            "generator": (x for x in marks),
        }
        return shapes[kind]

    report = check_grpo(TEXT, reward=reward, scale_rewards="none")
    judged = [f.position for f in report.findings if f.check == "advantage"]
    assert report.ok and judged == ["group=0", "group=1"], report


def test_debug_switch_shows_the_hidden_exception(monkeypatch):
    from rewardcheck.trl import check_grpo

    def reward(completions, **kwargs):
        raise KeyError("private-sentinel")

    quiet = str(check_grpo(TEXT, reward=reward, scale_rewards="none"))
    assert "ERROR" in quiet and "KeyError" in quiet and "REWARDCHECK_DEBUG=1" in quiet
    assert "private-sentinel" not in quiet
    monkeypatch.setenv("REWARDCHECK_DEBUG", "1")
    with pytest.raises(KeyError, match="private-sentinel"):
        check_grpo(TEXT, reward=reward, scale_rewards="none")


def test_untested_release_is_labelled_not_refused(monkeypatch):
    import rewardcheck._runner as runner
    from rewardcheck.trl import check_grpo

    monkeypatch.setattr(runner, "TESTED", ())
    report = check_grpo(TEXT, reward=correct, scale_rewards="group")
    assert report.ok and "(release outside the tested set)" in report.boundary, report

    def monitor(completions, **kwargs):
        return [0.0 for _ in completions]

    def abstaining(prompts, completions, **kwargs):
        return [
            None if c == "four" else x
            for c, x in zip(completions, correct(prompts, completions), strict=True)
        ]

    flipped = check_grpo(TEXT, reward=abstaining, scale_rewards="group", monitor_only=monitor)
    assert flipped.status == "FAIL" and "formula may differ" in flipped.note, flipped


def test_batch_scaling_uses_one_divisor_for_every_prompt():
    from rewardcheck.trl import check_grpo

    spreads = {"2 + 2 = ?": 1.0, "3 * 3 = ?": 20.0}  # the two prompts spread their scores apart

    def reward(prompts, completions, **kwargs):
        return [spreads[p] * len(c) for p, c in zip(prompts, completions, strict=True)]

    report = check_grpo(TEXT, reward=reward, scale_rewards="batch")
    assert report.ok and "scale_rewards=batch" in report.boundary, report
