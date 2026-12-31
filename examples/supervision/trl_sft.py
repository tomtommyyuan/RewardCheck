"""Trace the labels of TRL's SFT loss back to the chat messages they came from.

    python examples/supervision/trl_sft.py

Every token of the dataset gets its own vocabulary ID, so an ID that reaches the loss names
the message it came from. The real SFTTrainer prepares, packs and collates the rows, then
trains one epoch on CPU with a learning rate of zero. Needs trl, datasets and torch.
"""

import tempfile
from importlib.metadata import version

import torch
from datasets import Dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast, PrinterCallback
from trl import SFTConfig, SFTTrainer

from rewardcheck.supervision import Span, check_tokens

PAD, EOS = 0, 1  # no span holds these two IDs
# One (role, token count) per message. The first conversation calls a tool and reads the result.
CHATS = [
    [("system", 2), ("user", 3), ("assistant", 4), ("tool", 5), ("assistant", 3)],
    [("user", 4), ("assistant", 5)],
    [("system", 2), ("user", 2), ("assistant", 3), ("user", 2), ("assistant", 4)],
]


def record(chats, marked=("assistant",), limit=None):
    """Number every token once. The spans go to the check, the columns to the trainer.

    marked names the roles the dataset marks as trainable. limit is a declared max_length:
    the tokens it removes stay in the dataset and are left out of the record.
    """
    spans, columns, start = [], {"input_ids": [], "assistant_masks": []}, EOS + 1
    for sample, chat in enumerate(chats):
        row = []
        for turn, (role, count) in enumerate(chat):
            ids = list(range(start, start + count))
            kept = ids if limit is None else ids[: max(0, limit - len(row))]
            if kept:
                spans.append(Span(sample, turn, role, kept, tokens=kept))  # an ID is its token
            row += ids
            start += count
        marks = [int(role in marked) for role, count in chat for _ in range(count)]
        columns["input_ids"].append(row)
        columns["assistant_masks"].append(marks)
    return spans, columns


def make_trainer(columns, directory, seen, **options):
    """A real SFTTrainer on a one-layer GPT-2 that copies every batch its loss receives."""
    size = EOS + 1 + sum(map(len, columns["input_ids"]))
    words = Tokenizer(WordLevel({f"<{i}>": i for i in range(size)}, unk_token=f"<{EOS}>"))
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=words, pad_token=f"<{PAD}>", eos_token=f"<{EOS}>"
    )
    still = {"resid_pdrop": 0.0, "embd_pdrop": 0.0, "attn_pdrop": 0.0}  # one loss per batch
    shape = {"vocab_size": size, "n_positions": size, "n_embd": 16, "n_layer": 1, "n_head": 1}
    special = {"bos_token_id": EOS, "eos_token_id": EOS, "pad_token_id": PAD}

    class Audit(SFTTrainer):
        def compute_loss(self, model, inputs, *args, **kwargs):
            seen.append({k: v.clone() for k, v in inputs.items() if torch.is_tensor(v)})
            return super().compute_loss(model, inputs, *args, **kwargs)

    quiet = {"report_to": "none", "save_strategy": "no", "logging_strategy": "no"}
    args = SFTConfig(
        output_dir=str(directory),
        use_cpu=True,
        disable_tqdm=True,
        num_train_epochs=1,
        learning_rate=0.0,
        per_device_train_batch_size=2,
        **quiet,
        **options,
    )
    trainer = Audit(
        model=GPT2LMHeadModel(GPT2Config(**shape, **special, **still)),
        args=args,
        train_dataset=Dataset.from_dict(columns),
        processing_class=tokenizer,
    )
    trainer.remove_callback(PrinterCallback)
    return trainer


def at_loss(batch):
    """A Hugging Face causal model shifts inside its forward and ignores a label of -100."""
    ids, labels = batch["input_ids"], batch["labels"]
    return {
        "source_ids": ids[:, 1:],  # the label of every position that has an input
        "predicted_from": ids[:, :-1],  # the newest input behind the logits of that position
        "loss_mask": labels[:, 1:] != -100,
        "target_ids": labels[:, 1:],  # the token that the loss scores there
    }


def measured(trainer, batch):
    """Which labels move the loss, and the newest input of the row that moves each of them."""

    def loss(**changed):
        with torch.no_grad():  # the trainer's own loss, without recording the batch again
            return float(SFTTrainer.compute_loss(trainer, trainer.model, {**batch, **changed}))

    ids, labels = batch["input_ids"], batch["labels"]
    whole = loss()
    consumed = torch.zeros_like(labels, dtype=torch.bool)
    newest = torch.full_like(labels, -1)
    for row, column in (labels != -100).nonzero().tolist():
        without = labels.clone()
        without[row, column] = -100
        consumed[row, column] = loss(labels=without) != whole
        if not consumed[row, column]:
            continue
        alone = torch.full_like(labels, -100)
        alone[row, column] = labels[row, column]
        single = loss(labels=alone)
        for place in reversed(range(ids.shape[1])):
            other = ids.clone()
            other[row, place] = EOS
            if loss(labels=alone, input_ids=other) != single:
                newest[row, column] = ids[row, place]
                break
    return consumed, newest


def audit(chats, directory, marked=("assistant",), limit=None, train_on="assistant", **options):
    """Train one epoch and compare what the loss received with the roles it should learn."""
    spans, columns = record(chats, marked, limit)
    seen = []
    make_trainer(columns, directory, seen, **options).train()
    arrays = {"source_ids": [], "predicted_from": [], "loss_mask": [], "target_ids": []}
    for batch in seen:
        for name, value in at_loss(batch).items():
            arrays[name] += value.tolist()
    # The dataset's own mask, among the tokens that a declared limit keeps.
    known = {key for span in spans for key in span.ids}
    rows = zip(columns["input_ids"], columns["assistant_masks"], strict=True)
    upstream = [key for row in rows for key, on in zip(*row, strict=True) if on and key in known]
    return check_tokens(
        source_spans=spans, train_on=train_on, allowed_ids=upstream, name="sft", **arrays
    )


def main():
    print(f"TRL {version('trl')}")
    packed = {"packing": True, "max_length": 24}
    with tempfile.TemporaryDirectory() as directory:
        print(f"Padded rows              {audit(CHATS, directory).status}")
        print(f"Packed rows              {audit(CHATS, directory, **packed).status}")
        leaked = audit(CHATS, directory, marked=("assistant", "tool"), **packed)
        print(f"Tool result in the mask  {leaked.status}")
        print(leaked)
        seen = []
        trainer = make_trainer(record(CHATS)[1], directory, seen, **packed)
        trainer.train()
        consumed, newest = measured(trainer, seen[0])
        mask = at_loss(seen[0])["loss_mask"]
        same = not consumed[:, 0].any() and torch.equal(consumed[:, 1:], mask)
        same = same and torch.equal(newest[:, 1:][mask], at_loss(seen[0])["predicted_from"][mask])
        print(f"Changing one label or one input moves the loss where the record says: {same}")


if __name__ == "__main__":
    main()
