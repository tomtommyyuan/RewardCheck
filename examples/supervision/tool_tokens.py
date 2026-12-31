"""Run with Python 3.10+ and RewardCheck. No training framework or GPU required."""

from rewardcheck import supervision
from rewardcheck.supervision import Span

PAD = -1  # the ID of a padding position. No span holds it.
# Two rollouts as the sampler emitted them, one (source, token count) per message. In the
# first the model calls a tool, reads the result and answers. The second answers at once.
WITH_TOOL = [("prompt", 5), ("generated", 4), ("tool", 6), ("generated", 5)]
DIRECT = [("prompt", 3), ("generated", 6)]


def record(rollouts):
    """Number every token once. The spans go to the check, the rows to the trainer."""
    spans, rows, start = [], [], 0
    for sample, messages in enumerate(rollouts):
        rows.append([])
        for turn, (source, count) in enumerate(messages):
            ids = list(range(start, start + count))
            spans.append(Span(sample, turn, source, ids))
            rows[-1].append((source, list(ids)))
            start += count
    return spans, rows


def collate(rows):
    """Pad the prompt on the left and everything after it on the right."""
    prompt = max(len(messages[0][1]) for messages in rows)
    width = max(sum(len(ids) for _, ids in messages[1:]) for messages in rows)
    batch = {"ids": [], "attention_mask": [], "response_mask": []}
    for messages in rows:
        head = messages[0][1]
        tail = [(key, source == "generated") for source, ids in messages[1:] for key in ids]
        fill = width - len(tail)
        row = [PAD] * (prompt - len(head)) + head + [key for key, _ in tail] + [PAD] * fill
        batch["ids"].append(row)
        batch["attention_mask"].append([key != PAD for key in row])
        batch["response_mask"].append([sampled for _, sampled in tail] + [False] * fill)
    return batch, width


def policy_loss(batch, width, rule):
    """The labels, the inputs their logits are read at and the mask of one policy loss."""
    labels = [row[-width:] for row in batch["ids"]]
    scored_at = [row[-width - 1 : -1] for row in batch["ids"]]
    if rule == "attention mask":  # every real token after the prompt
        return labels, scored_at, [row[-width:] for row in batch["attention_mask"]]
    return labels, scored_at, batch["response_mask"]  # only what the model sampled


def audit(rollouts, rule):
    spans, rows = record(rollouts)
    batch, width = collate(rows)
    labels, scored_at, mask = policy_loss(batch, width, rule)
    return supervision.check_tokens(
        source_spans=spans,
        train_on="generated",
        source_ids=labels,
        predicted_from=scored_at,
        loss_mask=mask,
        name="policy",
    )


def upstream(rollouts):
    """Check the mask that the batch carries, without looking at any loss."""
    spans, rows = record(rollouts)
    batch, width = collate(rows)
    pairs = zip(batch["ids"], batch["response_mask"], strict=True)
    marked = [key for row, mask in pairs for key, on in zip(row[-width:], mask, strict=True) if on]
    return supervision.check_tokens(source_spans=spans, train_on="generated", allowed_ids=marked)


def main():
    cases = {"Tool call": [WITH_TOOL, DIRECT], "No tool": [DIRECT, DIRECT]}
    for label, rollouts in cases.items():
        for rule in ("attention mask", "response mask"):
            print(f"{label:<10} {rule:<15} {audit(rollouts, rule).status}")
    print(audit(cases["Tool call"], "attention mask"))
    coverage = upstream(cases["Tool call"]).coverage
    print(f"The response mask alone: allowed={coverage['allowed']}", end=" ")
    print(f"membership={coverage['membership']}")


if __name__ == "__main__":
    main()
