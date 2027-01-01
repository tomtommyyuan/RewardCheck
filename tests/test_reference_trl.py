"""Run one disposable CPU pair through the pinned TRL DPO loss and cache."""

from copy import deepcopy
from dataclasses import replace

import pytest

from rewardcheck import reference
from rewardcheck._text import tokenizer
from rewardcheck.reference import Probe, Score


@pytest.mark.trl
@pytest.mark.pinned
@pytest.mark.parametrize("repeats", [0, 32, 256])
def test_precomputed_reference_survives_actor_step(tmp_path, repeats):
    """Longer completions add up hundreds of float32 scores into one stored number."""
    import torch
    from datasets import Dataset
    from transformers import GPT2Config, GPT2LMHeadModel
    from trl import DPOConfig, DPOTrainer

    torch.manual_seed(17)
    tok = tokenizer()
    original = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=len(tok),
            n_layer=1,
            n_head=1,
            n_embd=16,
            n_positions=1024,
            bos_token_id=tok.eos_token_id,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id,
        )
    ).eval()
    sides = ("chosen", "rejected")
    pair = {"prompt": "Q", "chosen": "A" + "BA" * repeats, "rejected": "B" + "AB" * repeats}
    probes, baseline = {}, {}
    with torch.no_grad():
        for key, side in enumerate(sides):
            tokens = (*tok.encode(pair["prompt"] + pair[side]), tok.eos_token_id)
            span = tuple(range(len(tokens)))
            mask = (False, *[True] * (len(tokens) - 1))
            p = Probe(tokens, span, mask, "plain", "raw", "v0", 5, side)
            probes[key] = p
            logits = original(torch.tensor([tokens])).logits[0]
            logp = logits.log_softmax(-1)[span[:-1], tokens[1:]].tolist()
            baseline[key] = Score(p, [0, *logp], "independent")

    trainer = DPOTrainer(
        model=deepcopy(original),
        args=DPOConfig(
            output_dir=str(tmp_path),
            use_cpu=True,
            bf16=False,
            activation_checkpointing=False,
            dataloader_pin_memory=False,
            precompute_ref_log_probs=True,
            report_to="none",
            disable_tqdm=True,
            loss_type="sigmoid",
            beta=0.2,
            max_length=None,
        ),
        train_dataset=Dataset.from_list([pair]),
        processing_class=tok,
    )
    row = trainer.train_dataset[0]
    keys = [f"ref_{side}_logps" for side in sides]
    cached = {}
    for i, side in enumerate(sides):
        tokens = tuple(row["prompt_ids"] + row[f"{side}_ids"])
        binding = replace(probes[i], tokens=tokens)
        cached[i] = Score(binding, row[keys[i]], "cache")

    optimizer = torch.optim.SGD(trainer.model.parameters(), lr=0.05)
    trainer.model.train()
    for step in range(2):
        batch = trainer.data_collator([row])
        loss = trainer.compute_loss(trainer.model, batch)
        metrics = trainer._metrics["train"]
        actor, observed = {}, {}
        for i, side in enumerate(sides):
            binding = replace(
                probes[i],
                tokens=tuple(batch["input_ids"][i].tolist()),
                mask=tuple(batch["completion_mask"][i].bool().tolist()),
            )
            observed[i] = Score(binding, batch[keys[i]].item(), "cache")
            actor[i] = Score(
                replace(binding, version=f"v{step}"), metrics[f"logps/{side}"][-1], "actor"
            )
        reference.check_scores(probes, baseline, observed, cached=cached).assert_ok(
            require=("reference", "cache")
        )
        reference.check_dpo(
            probes,
            actor,
            observed,
            beta=0.2,
            losses={5: loss.item()},
            margins={5: metrics["rewards/margins"][-1] / 0.2},
        ).assert_ok(require=("pairs", "margin", "loss"))
        if step == 0:
            loss.backward()
            optimizer.step()
    assert metrics["rewards/margins"][-1] > 0

    # Inject a wrong cache lookup before TRL collates this pair.
    swapped = {**row, keys[0]: row[keys[1]], keys[1]: row[keys[0]]}
    batch = trainer.data_collator([swapped])
    misread = {i: replace(observed[i], logprobs=batch[name].item()) for i, name in enumerate(keys)}
    report = reference.check_scores(probes, baseline, misread, cached=cached)
    assert report.coverage["reference"] == "FAIL"
    assert report.coverage["cache"] == "PASS"


@pytest.mark.trl
def test_cache_read_detects_overlapping_tensor_views_across_probe_ids():
    import torch

    p = Probe((1, 2), (0, 1), (False, True), "plain", "raw", "v0")
    probes = {0: p, 1: p}
    storage = torch.tensor([[0, -2], [0, -2], [0, -2], [0, -2]])
    expected = {i: Score(p, -2, "independent") for i in probes}
    writes = {i: Score(p, storage[i], "cache") for i in probes}
    reads = {i: Score(p, storage[i + 2], "cache") for i in probes}
    reference.check_scores(probes, expected, reads, cached=writes).assert_ok()
    reads[0] = Score(p, storage[1, :], "cache")
    report = reference.check_scores(probes, expected, reads, cached=writes)
    assert report.coverage["cache_read"] == "UNKNOWN"
