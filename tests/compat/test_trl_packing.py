"""TRL before 0.20.0 dropped the assistant and completion masks when it packed a dataset.

Packing kept only input_ids (huggingface/trl#3749). Every token became a label, and the first
token of a sequence was predicted from the sequence packed before it. The check has to name
those tokens on a release it was never fitted to, and pass the same rows without packing.
"""

import runpy
from pathlib import Path

import pytest

pytestmark = pytest.mark.compat
EXAMPLE = Path(__file__).parents[2] / "examples/supervision/trl_sft.py"
REQUIRED = ("membership", "label_alignment")
PACKED = {"packing": True, "max_length": 24}


@pytest.fixture(scope="module")
def sft():
    return runpy.run_path(str(EXAMPLE))


def test_packing_that_drops_the_mask_trains_on_every_role(sft, tmp_path):
    report = sft["audit"](sft["CHATS"], tmp_path, **PACKED)
    assert report.coverage == {
        "membership": "FAIL",
        "label_alignment": "FAIL",
        "allowed": "PASS",  # the dataset marked the right tokens
        "visible": "NOT_CHECKED",
    }
    extra = [f for f in report.findings if f.check == "membership" and f.status == "FAIL"]
    assert all(f.expected == 0 and f.reason.startswith("extra uses, source=") for f in extra)
    # 39 tokens, 19 of them from the assistant. The first token of the packed row has no input.
    assert sum(f.observed for f in extra) == 19
    tool = [(f.position, f.observed) for f in extra if f.reason.endswith("source=tool")]
    assert tool == [("sample=0 turn=3 offset=0..4", 5)]
    crossed = [f for f in report.findings if f.check == "label_alignment"]
    assert len(crossed) == 2 and all(f.reason.endswith("another sample") for f in crossed)
    assert all(f.position.endswith("turn=0 offset=0") for f in crossed)
    assert report.note.startswith("19 extra and 0 missing labels. Extra by source: ")
    assert report.note.endswith("so the difference arises after it.")


def test_the_same_rows_pass_without_packing(sft, tmp_path):
    report = sft["audit"](sft["CHATS"], tmp_path)
    report.assert_ok(require=REQUIRED)
    assert "19 labels match" in str(report)
    assert "19 label tokens match the recorded tokens" in str(report)


@pytest.mark.parametrize("options", [{}, PACKED], ids=["padded", "packed"])
def test_changing_one_label_or_input_moves_the_loss_where_the_record_says(sft, tmp_path, options):
    import torch

    seen = []
    trainer = sft["make_trainer"](sft["record"](sft["CHATS"])[1], tmp_path, seen, **options)
    trainer.train()
    assert seen
    for batch in seen:
        consumed, newest = sft["measured"](trainer, batch)
        record = sft["at_loss"](batch)
        mask = record["loss_mask"]
        assert not consumed[:, 0].any() and torch.equal(consumed[:, 1:], mask)
        assert torch.equal(newest[:, 1:][mask], record["predicted_from"][mask])
