"""TRL's real SFTTrainer on CPU: every label its loss receives, traced back to a chat message."""

import runpy
from pathlib import Path

import pytest

# Pinned: TRL 1.15.0 computes this loss with a Triton kernel and cannot run it on CPU.
pytestmark = [pytest.mark.trl, pytest.mark.pinned]
EXAMPLE = Path(__file__).parents[1] / "examples/supervision/trl_sft.py"
REQUIRED = ("membership", "label_alignment")
PACKED = {"packing": True, "max_length": 24}
ROLES = ("system", "user", "assistant", "tool")
UNSEEN = "missing uses, never reached the loss"


@pytest.fixture(scope="module")
def sft():
    return runpy.run_path(str(EXAMPLE))


def failures(report):
    return [
        (f.check, f.position, f.expected, f.observed, f.reason)
        for f in report.findings
        if f.status == "FAIL"
    ]


@pytest.mark.parametrize("options", [{}, PACKED], ids=["padded", "packed"])
def test_only_assistant_tokens_are_labels_with_and_without_a_tool(sft, tmp_path, options):
    with_tool = sft["audit"](sft["CHATS"], tmp_path, **options)
    with_tool.assert_ok(require=REQUIRED)
    assert "19 labels match" in str(with_tool) and with_tool.coverage["allowed"] == "PASS"
    assert "19 label tokens match the recorded tokens" in str(with_tool)
    control = sft["audit"](sft["CHATS"][1:], tmp_path, **options)
    control.assert_ok(require=REQUIRED)
    assert "12 labels match" in str(control)


def test_a_tool_result_marked_trainable_is_located_after_packing(sft, tmp_path):
    report = sft["audit"](sft["CHATS"], tmp_path, marked=("assistant", "tool"), **PACKED)
    where = ("sample=0 turn=3 offset=0..4", 0, 5, "extra uses, source=tool")
    assert failures(report) == [("membership", *where), ("allowed", *where)]
    assert report.coverage["label_alignment"] == "PASS"
    assert report.note == "5 extra and 0 missing labels. Extra by source: tool 5."


def test_truncation_is_reported_until_the_record_declares_it(sft, tmp_path):
    cut = sft["audit"](sft["CHATS"], tmp_path, max_length=12)
    assert failures(cut) == [
        ("membership", "sample=0 turn=4 offset=0..2", 3, 0, UNSEEN),
        ("membership", "sample=2 turn=4 offset=3", 1, 0, UNSEEN),
    ]
    assert cut.coverage["allowed"] == "PASS" and "the difference arises after it" in cut.note
    sft["audit"](sft["CHATS"], tmp_path, max_length=12, limit=12).assert_ok(require=REQUIRED)


def test_a_sample_that_truncation_leaves_without_a_label_is_named(sft, tmp_path):
    cut = sft["audit"](sft["CHATS"], tmp_path, max_length=5)
    lost = "no label of this sample is consumed, never reached the loss"
    assert failures(cut)[0] == ("membership", "sample=0", 7, 0, lost)
    declared = sft["audit"](sft["CHATS"], tmp_path, max_length=5, limit=5)
    empty = ("membership", "sample=0", None, None, "no token of this sample is a label")
    assert failures(declared) == [empty] and declared.coverage["allowed"] == "PASS"


def test_wrapped_packing_predicts_a_first_token_from_another_sample(sft, tmp_path):
    plain = {"marked": ROLES, "train_on": ROLES, **PACKED}
    # The default strategy keeps the first token of every packed sequence out of the loss.
    sft["audit"](sft["CHATS"], tmp_path, **plain).assert_ok(require=REQUIRED)
    wrapped = sft["audit"](sft["CHATS"], tmp_path, packing_strategy="wrapped", **plain)
    first = "extra uses, the first token of a sample has no input to be predicted from"
    assert failures(wrapped) == [
        ("membership", "sample=1 turn=0 offset=0", 0, 1, first),
        ("membership", "sample=1 turn=1 offset=3", 1, 0, UNSEEN),  # it opens the second row
        ("membership", "sample=2 turn=0 offset=0", 0, 1, first),
        *(
            ("label_alignment", f"sample={sample} turn=0 offset=0", None, None, reason)
            for sample, reason in (
                (1, "predicted from sample=0 turn=4 offset=2, another sample"),
                (2, "predicted from sample=1 turn=1 offset=4, another sample"),
            )
        ),
    ]


@pytest.mark.parametrize("options", [{}, PACKED], ids=["padded", "packed"])
def test_changing_one_label_or_input_moves_the_loss_where_the_record_says(sft, tmp_path, options):
    import torch

    seen = []
    trainer = sft["make_trainer"](sft["record"](sft["CHATS"])[1], tmp_path, seen, **options)
    trainer.train()
    labels = 0
    for batch in seen:
        consumed, newest = sft["measured"](trainer, batch)
        record = sft["at_loss"](batch)
        mask = record["loss_mask"]
        assert not consumed[:, 0].any() and torch.equal(consumed[:, 1:], mask)
        assert torch.equal(newest[:, 1:][mask], record["predicted_from"][mask])
        labels += int(mask.sum())
    assert labels == 19


def test_the_example_prints_what_it_found(capsys):
    runpy.run_path(str(EXAMPLE), run_name="__main__")
    printed = capsys.readouterr().out
    assert "Padded rows              PASS" in printed
    assert "Packed rows              PASS" in printed
    assert "Tool result in the mask  FAIL" in printed
    assert "FAIL membership sample=0 turn=3 offset=0..4 expected=0 observed=5" in printed
    assert "moves the loss where the record says: True" in printed
