"""Byte-exact text for TRL batches: every UTF-8 byte is one token and nothing is merged."""

import json
from collections.abc import Callable
from typing import Any

PAD, EOS = "<pad>", "<eos>"
LIMIT = 8192  # UTF-8 bytes per prompt or answer
# The trainer asks a chat tokenizer for its end of turn. Prompt IDs never come from here.
TEMPLATE = "{% for m in messages %}{{ m['role'] }}: {{ m['content'] }}\n{% endfor %}"
Rollout = Callable[[list[Any], Any], dict[str, Any]]


def canon(prompt: Any) -> str:
    """Identity of a prompt: the text itself, or one canonical line for chat messages."""
    if isinstance(prompt, str):
        return prompt
    messages = [{k: m[k] for k in sorted(m) if m[k] is not None} for m in prompt]
    fields = [m.get(k) for m in messages for k in ("role", "content")]
    if not fields or not all(isinstance(field, str) for field in fields):
        raise TypeError("Chat prompts need messages with a role and text content")
    return json.dumps(messages, ensure_ascii=False, separators=(",", ":"))


def tokenizer(chat: bool = False) -> Any:
    from tokenizers import Tokenizer, decoders, pre_tokenizers
    from tokenizers.models import BPE
    from transformers import PreTrainedTokenizerFast

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {token: i for i, token in enumerate([PAD, EOS, *alphabet])}
    core = Tokenizer(BPE(vocab=vocab, merges=[], dropout=None))
    core.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    core.decoder = decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=core,
        pad_token=PAD,
        eos_token=EOS,
        clean_up_tokenization_spaces=False,
    )
    if chat:
        tok.chat_template = TEMPLATE
    return tok


def _raw_decode(tok: Any, ids: list[int]) -> str:
    return str(tok.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False))


def _encode(tok: Any, text: str) -> list[int]:
    """One ordinary token per UTF-8 byte. Text that spells a special token is refused."""
    ids = list(tok(text, add_special_tokens=False)["input_ids"])
    special = {tok.pad_token_id, tok.eos_token_id}
    if len(ids) != len(text.encode()) or special & set(ids) or _raw_decode(tok, ids) != text:
        raise ValueError("Text is not byte-exact or contains a special token")
    return ids


def _decode(tok: Any, ids: list[int]) -> str:
    text = _raw_decode(tok, ids)
    if _encode(tok, text) != ids:
        raise ValueError("Token IDs are not byte-exact text")
    return text


def rollout(groups: dict[str, list[str]], tok: Any) -> Rollout:
    """TRL repeats each prompt. Follow the sampler's order, not file order."""
    eos = tok.eos_token_id
    encoded = {
        prompt: (_encode(tok, prompt), [[*_encode(tok, answer), eos] for answer in answers])
        for prompt, answers in groups.items()
    }
    if len({tuple(ids) for ids, _ in encoded.values()}) != len(encoded):
        raise ValueError("Prompts collide after tokenization")

    def run(prompts: list[Any], trainer: Any) -> dict[str, Any]:
        limit = getattr(trainer, "max_completion_length", None)
        remaining = {prompt: iter(answers) for prompt, (_, answers) in encoded.items()}
        prompt_ids, completion_ids = [], []
        for prompt in map(canon, prompts):
            ids = next(remaining[prompt], None) if prompt in remaining else None
            if ids is None:
                raise ValueError("Prompt is unknown or sampled more often than its group size")
            if limit is not None and len(ids) > limit:
                raise ValueError("Completion would be truncated")
            prompt_ids.append(list(encoded[prompt][0]))
            completion_ids.append(list(ids))
        return {"prompt_ids": prompt_ids, "completion_ids": completion_ids, "logprobs": None}

    return run


def _unpad(ids: list[int], mask: list[int], pad: int, *, left: bool) -> list[int]:
    """Check the mask shape, then check separately that the IDs agree with it."""
    count = sum(m == 1 for m in mask)
    fill = len(ids) - count
    want = [0] * fill + [1] * count if left else [1] * count + [0] * fill
    if len(ids) != len(mask) or mask != want:
        raise ValueError("Mask is not one contiguous run on the expected side")
    real, padding = (ids[fill:], ids[:fill]) if left else (ids[:count], ids[count:])
    if pad in real or any(i != pad for i in padding):
        raise ValueError("Mask and padding token IDs disagree")
    return real


def decode_batch(tok: Any, inputs: dict[str, Any]) -> list[tuple[str, str]]:
    """(prompt, completion) per row, from the IDs the trainer actually holds."""
    pad, eos = tok.pad_token_id, tok.eos_token_id
    if pad is None or eos is None or pad == eos:
        raise ValueError("PAD and EOS must be separate tokens")
    fields = ("prompt_ids", "prompt_mask", "completion_ids", "completion_mask")
    columns = [inputs[name].detach().cpu().tolist() for name in fields]
    rows = []
    for prompt, prompt_mask, answer, mask in zip(*columns, strict=True):
        prompt = _unpad(prompt, prompt_mask, pad, left=True)
        answer = _unpad(answer, mask, pad, left=False)
        if eos in prompt or answer.count(eos) != 1 or answer[-1] != eos:
            raise ValueError("Expected exactly one EOS, ending the completion")
        rows.append((_decode(tok, prompt), _decode(tok, answer[:-1])))
    return rows
