"""Audit the hand-written RC01 exam independently of RewardCheck and TRL."""

import json
from pathlib import Path
from statistics import mean

RC01 = json.loads(
    (Path(__file__).parents[1] / "tests/fixtures/rc01.json").read_text(encoding="utf-8")
)


def test_samples_have_distinct_identities_and_no_answers() -> None:
    rows = RC01["samples"]
    assert RC01["id"] == "RC01"
    assert len(rows) == len({(r["prompt"], r["completion"]) for r in rows}) == 4
    assert all(r.keys() == {"id", "group", "prompt", "reference", "completion"} for r in rows)
    assert {r["id"]: (r["group"], r["prompt"], r["reference"], r["completion"]) for r in rows} == {
        "a1": ("A", "PA", "0000", "0000"),
        "a2": ("A", "PA", "0000", "1111"),
        "b1": ("B", "PB", "1010", "1011"),
        "b2": ("B", "PB", "1010", "1001"),
    }


def test_answer_key_distinguishes_group_centering_and_reward_swaps() -> None:
    rows = RC01["samples"]
    answers = RC01["answer_key"]
    rewards = {
        r["id"]: sum(a == b for a, b in zip(r["reference"], r["completion"], strict=True)) / 4
        for r in rows
    }
    assert all(not isinstance(v["reward"], bool) for v in answers.values())
    assert {k: v["reward"] for k, v in answers.items()} == rewards
    means = {g: mean(rewards[r["id"]] for r in rows if r["group"] == g) for g in ("A", "B")}
    assert means == {"A": 0.5, "B": 0.625}
    assert mean(rewards.values()) == 0.5625
    advantages = {k: v["advantage"] for k, v in answers.items()}
    assert advantages == {r["id"]: rewards[r["id"]] - means[r["group"]] for r in rows}
    assert len(set(advantages.values())) == 4
    assert advantages["a1"] == -advantages["a2"] == 0.5
    assert advantages["b1"] == -advantages["b2"] == 0.125


def test_blind_control_labels() -> None:
    controls = RC01["evaluation_only"]
    assert len(controls) == 5
    assert {c["variant"]: (c["verdict"], c["affected"]) for c in controls} == {
        "clean": ("PASS", []),
        "swap_rewards_before_recording_a1_a2": ("FAIL", ["a1", "a2"]),
        "permute_complete_rows_after_scoring": ("PASS", []),
        "duplicate_identity_without_independent_key": ("UNKNOWN", []),
        "restore_original_grader": ("PASS", []),
    }
    assert {c["variant"]: c["order"] for c in controls if "order" in c} == {
        "permute_complete_rows_after_scoring": ["b2", "a1", "b1", "a2"]
    }
