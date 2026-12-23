from types import SimpleNamespace
from typing import Any

import pytest

from rewardcheck._text import decode_batch, rollout, tokenizer

pytestmark = pytest.mark.trl

P1, P2 = "héllo 中文 🙂?", " 7"
GROUPS = {
    P1: ["007", "7", " 7", "7 ", "a\n\tb  c"],
    P2: ["007", "naïve é", "e\u0301", "\u00e9", "<eos >"],
}
MUTATIONS = [
    ("completion_mask", 0, 1, 0),  # hole
    ("completion_mask", 0, 0, 2),  # not a mask value
    ("completion_mask", 1, 1, 0),  # EOS masked out
    ("completion_mask", 1, 2, 1),  # padding unmasked
    ("completion_ids", 0, 3, 5),  # EOS missing, as after truncation
    ("completion_ids", 0, 1, 1),  # two EOS
    ("completion_ids", 1, 3, 9),  # text hidden in padding
    ("prompt_mask", 0, 3, 0),  # hole
    ("prompt_mask", 2, 0, 1),  # padding unmasked
    ("prompt_ids", 0, 0, 1),  # EOS in prompt
    ("prompt_ids", 2, 0, 9),  # text hidden in padding
    ("prompt_ids", 0, 1, 5),  # broken multibyte sequence
]


@pytest.fixture(scope="module")
def tok() -> Any:

    return tokenizer()


def batch(tok: Any, prompts: list[str]) -> dict[str, Any]:
    """Pad as TRL does: prompts on the left, completions on the right."""
    import torch

    out = rollout(GROUPS, tok)(prompts, None)
    assert out["logprobs"] is None
    inputs = {}
    for name, left in (("prompt", True), ("completion", False)):
        rows = out[f"{name}_ids"]
        fills = [max(map(len, rows)) - len(row) for row in rows]
        pads = [[tok.pad_token_id] * fill for fill in fills]
        ids = [p + row if left else row + p for row, p in zip(rows, pads, strict=True)]
        ones = [[1] * len(row) for row in rows]
        zeros = [[0] * fill for fill in fills]
        mask = [z + o if left else o + z for o, z in zip(ones, zeros, strict=True)]
        inputs[f"{name}_ids"], inputs[f"{name}_mask"] = torch.tensor(ids), torch.tensor(mask)
    return inputs


def test_every_utf8_byte_is_one_token(tok: Any) -> None:
    assert (tok.pad_token_id, tok.eos_token_id, len(tok)) == (0, 1, 258)
    for text in [P1, *GROUPS[P1], *GROUPS[P2]]:
        ids = tok(text, add_special_tokens=False)["input_ids"]
        assert len(ids) == len(text.encode())
        assert not {0, 1} & set(ids)
        assert tok.decode(ids) == text
    assert len(tok("🙂", add_special_tokens=False)["input_ids"]) == 4


def test_round_trip_follows_sampler_order(tok: Any) -> None:
    prompts = [P2, P1, P1, P2, P1, P2, P2, P1, P1, P2]
    answers = {prompt: iter(group) for prompt, group in GROUPS.items()}
    expected = [(prompt, next(answers[prompt])) for prompt in prompts]
    inputs = batch(tok, prompts)
    assert decode_batch(tok, inputs) == expected
    assert (P1, "007") in expected and (P2, "007") in expected  # cross-group repeat
    assert (inputs["completion_ids"] == tok.eos_token_id).sum(dim=1).tolist() == [1] * 10
    assert inputs["prompt_mask"][0].tolist()[:2] == [0, 0]  # left padded
    assert inputs["completion_mask"][0].tolist()[-2:] == [0, 0]  # right padded


@pytest.mark.parametrize("groups", [{"p": ["a<eos>b"]}, {"<pad>": ["a"]}, {"p": ["<eos>"]}])
def test_rollout_rejects_special_token_text(tok: Any, groups: dict[str, list[str]]) -> None:
    with pytest.raises(ValueError):
        rollout(groups, tok)


def test_rollout_rejects_unknown_exhausted_and_oversize(tok: Any) -> None:
    run = rollout(GROUPS, tok)
    with pytest.raises(ValueError):
        run(["7"], None)
    with pytest.raises(ValueError):
        run([P1] * 6, None)
    assert len(run([P1] * 5, None)["completion_ids"]) == 5  # each call starts afresh
    assert run([P2], SimpleNamespace(max_completion_length=4))["completion_ids"][0][-1] == 1
    with pytest.raises(ValueError):
        run([P2], SimpleNamespace(max_completion_length=3))


@pytest.mark.parametrize(("field", "row", "col", "value"), MUTATIONS)
def test_decode_rejects_bad_layout(tok: Any, field: str, row: int, col: int, value: int) -> None:
    inputs = batch(tok, [P1, P1, P2])
    assert decode_batch(tok, inputs) == [(P1, "007"), (P1, "7"), (P2, "007")]
    inputs[field][row, col] = value
    with pytest.raises(ValueError):
        decode_batch(tok, inputs)


def test_decode_rejects_ragged_batch(tok: Any) -> None:
    inputs = batch(tok, [P1, P2])
    inputs["completion_mask"] = inputs["completion_mask"][:1]
    with pytest.raises(ValueError):
        decode_batch(tok, inputs)
