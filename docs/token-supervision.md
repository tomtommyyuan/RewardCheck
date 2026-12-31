# Token supervision and label alignment

A chat batch holds tokens the model should read and tokens it should learn. System
prompts, user turns, earlier messages and tool results are context. Only the tokens the
policy samples now, or the answers of a supervised dataset, are labels. Truncation,
packing, a mask built for another purpose and a label shifted by the wrong amount each
change that set. No shape changes and nothing raises.

`supervision.check_tokens` follows every token from the message it came from to the
loss. It compares the labels the loss consumed with the sources declared as labels, and
the input behind each label with the token before it.

## Check one loss

```python
from rewardcheck import supervision
from rewardcheck.supervision import Span

# One rollout as the sampler emitted it. Every token has an ID that is never reused.
spans = [
    Span(sample=0, turn=0, source="prompt", ids=range(0, 5)),
    Span(sample=0, turn=1, source="generated", ids=range(5, 9)),  # a tool call
    Span(sample=0, turn=2, source="tool", ids=range(9, 15)),  # its result
    Span(sample=0, turn=3, source="generated", ids=range(15, 20)),  # the answer
]
ids = list(range(20))  # the same IDs, read from the batch after collation
report = supervision.check_tokens(
    source_spans=spans,
    train_on="generated",
    source_ids=[ids[5:]],  # the label at each position of the loss
    predicted_from=[ids[4:-1]],  # the input behind the logits of that position
    loss_mask=[[True] * 15],  # this loss keeps every attended token after the prompt
    name="policy",
)
print(report)
```

```text
FAIL [policy, train_on=generated, samples=1]
  FAIL membership sample=0 turn=2 offset=0..5 expected=0 observed=6 delta=+6 extra uses, source=tool
  note: 6 extra and 0 missing labels. Extra by source: tool 6.
  coverage: membership=FAIL label_alignment=PASS allowed=NOT_CHECKED visible=NOT_CHECKED
  next: Record the label IDs and the mask where this loss is reduced, after its last filter.
```

The six tokens of the tool result are in the policy loss. The finding names the sample,
the message and the offsets inside it. With
`loss_mask=[[True] * 4 + [False] * 6 + [True] * 5]` the same call passes. In a test,
require both checks so that missing evidence blocks as well.

```python
report.assert_ok(require=("membership", "label_alignment"))
```

## Record where every token came from

Build the spans from the sampler's events or the raw messages, before the batch exists.
A record read back from the batch repeats the batch's mistake, and spans that share
storage with the arrays below give `UNKNOWN`.

| Field | What to record |
|---|---|
| `sample` | The index of the conversation or rollout. |
| `turn` | The index of the message inside it. Several spans may share a turn, such as a template prefix and the content after it. |
| `source` | A name of your choice for where the tokens came from, such as `system`, `user`, `history`, `tool` or `generated`. |
| `ids` | One integer per token, in order. No ID is used twice in the batch. |
| `tokens` | Optional. The vocabulary ID of each token. `target_ids` and `pad_id` are compared with it. |

`train_on` names the source, or several, whose tokens are labels. The source decides the
rule. If an assistant message from the history is context and one the policy samples now
is a label, give them two source names.

| Tokens | The model reads them | Label |
|---|---|---|
| System prompt, user turns and earlier messages | yes | no |
| A tool call the policy emits now | yes | yes |
| A tool result | yes | no |
| The final answer | yes | yes |
| Padding | no | no |

Three rules follow from the record alone. The first token of a sample has no input to
be predicted from, so it is never a label. A sample without any label fails. It adds
nothing to the loss and can turn a per-sample mean into `nan`. A token that a declared
length limit removes is left out of the record. Truncation that nobody declared then
shows up as missing labels.

## Read the IDs where the loss is reduced

Send an array of the same IDs through every transform the tokens go through:
truncation, packing, reordering, padding and the causal shift. Give padding an ID that
no span holds. Then read these arrays in one layout at the loss.

| Argument | What to read |
|---|---|
| `source_ids` | The ID of the label at each position, after the real shift. |
| `loss_mask` | The positions left after the last filter of this loss. |
| `predicted_from` | The ID of the newest input token behind the logits of that position. |
| `target_ids` | The vocabulary ID of each label, as the loss receives it. It is compared with `Span.tokens`. |

`membership` needs the first two. `label_alignment` needs one of the other two and
checks each one you record. `target_ids` shows a label array that was cut, packed or
shifted differently from the IDs. Both of those arrays ride with the labels, so
`target_ids` cannot show which logits a label is scored against. `predicted_from` shows
that, including a label predicted from itself or from another sample. Record both where
you can.

Slice the ID array with the expressions that slice the logits and the labels. A policy
loss over a response window of `width` tokens usually reads logits at
`[:, -width - 1 : -1]` and labels at `[:, -width:]`. A Hugging Face causal language
model shifts inside its forward and ignores a label of -100.

```python
import torch

ids = torch.tensor([[7, 8, 9, 10, 11, 0]])  # the ID column of one padded row
labels = torch.tensor([[-100, -100, 42, 43, 2, -100]])  # the labels the model receives
record = {
    "source_ids": ids[:, 1:],
    "loss_mask": labels[:, 1:] != -100,
    "predicted_from": ids[:, :-1],
    "target_ids": labels[:, 1:],
}
spans = [
    Span(0, 0, "user", [7, 8], tokens=[40, 41]),
    Span(0, 1, "assistant", [9, 10, 11], tokens=[42, 43, 2]),
]
supervision.check_tokens(source_spans=spans, train_on="assistant", **record).assert_ok(
    require=("membership", "label_alignment")
)
```

A pipeline that keeps only `input_ids` drops a second column of IDs. Give every token
of the audit batch its own vocabulary ID instead. The token that reaches the loss is
then its ID, and `Span.tokens` repeats `Span.ids`. Such a batch holds no real text.
Lengths still decide what truncation and packing do.

A mask from the tokenizer, the sampler or the collator shows what was meant to be
trained. It does not show what the loss consumed. Pass the IDs under it as `allowed_ids`
and the IDs under the attention mask as `visible_ids`. Each is compared with the record
on its own, and `membership` stays `UNKNOWN` until a `loss_mask` arrives. A mask may
mark the first token of a sample. `allowed` ignores that token, because no loss can
predict it.

```python
spans = [Span(0, 0, "user", [7, 8]), Span(0, 1, "assistant", [9, 10, 11])]
upstream = supervision.check_tokens(
    source_spans=spans,
    train_on="assistant",
    allowed_ids=[9, 10, 11],  # under the assistant mask of the dataset
    visible_ids=[7, 8, 9, 10, 11],  # under the attention mask of the batch
)
assert upstream.coverage == {
    "membership": "UNKNOWN",
    "label_alignment": "UNKNOWN",
    "allowed": "PASS",
    "visible": "PASS",
}
```

When `allowed` passes and `membership` fails, the note ends with `The upstream mask
matches the declaration, so the difference arises after it.`

### Check the recording point

The check compares records. To see that a record is read at the right place, change
one thing at a time and watch the loss. Replace one label by the ignored value. The
loss moves exactly when that label is consumed. Then keep that label alone and change
one input token at a time, starting at the end of the row. The first change that moves
the loss is the newest input the prediction depends on. The `measured` function of
[the TRL example](../examples/supervision/trl_sft.py) does both for every label of a
batch and compares the result with the record.

## Read the result

| What the records show | Result |
|---|---|
| The loss consumes exactly the tokens of the declared sources, and every recorded alignment array agrees with the record | PASS |
| A token of another source is consumed | `membership` FAIL at its sample, turn and offsets, with the source |
| A label is masked out, or its ID never reaches the loss | `membership` FAIL, `masked out at the loss` or `never reached the loss` |
| No label of a sample is consumed, or the record gives a sample no label | `membership` FAIL at the sample |
| The first token of a sample is consumed | `membership` FAIL, `the first token of a sample has no input to be predicted from` |
| A label is predicted from itself, from a later token, from more than one token back, from another sample or from an ID that no span holds | `label_alignment` FAIL at the label, with the position it was predicted from |
| `target_ids` differs from `Span.tokens` at a consumed label | `label_alignment` FAIL, `label token differs from the recorded token` |
| `target_ids` for spans without `tokens` | `label_alignment` UNKNOWN |
| A consumed or marked ID that no span holds | FAIL, `not in the source record` |
| No `loss_mask` | `membership` and `label_alignment` UNKNOWN |
| `loss_mask` without `source_ids` | `membership` FAIL when the number of labels differs, UNKNOWN otherwise |
| Neither `predicted_from` nor `target_ids` | `label_alignment` UNKNOWN |
| Arrays of different layouts, or a mask cell that is not a bool or an exact 0 or 1 | `membership` and `label_alignment` UNKNOWN |
| A mask cell that is not finite | `membership` FAIL at its index |
| Spans and arrays share storage | UNKNOWN for every requested check |
| An invalid span, a `train_on` that names no recorded source or an invalid `pad_id` | UNKNOWN for every requested check |

Missing evidence never hides a known contradiction. Without `predicted_from` and
`target_ids`, a tool result in the loss still fails `membership`.

Neighbouring tokens of one message that fail for the same reason share one finding. Its
position gives the offset range and its counts are sums. The note counts the extra and
the missing labels and lists the extra ones by source. With `pad_id` and `Span.tokens`,
a missing label whose token shares the padding ID says so. An end-of-sequence token
that doubles as padding is the usual case.

The check runs in plain Python. A few samples that cover every kind of message are
enough to check a pipeline.

## What a pass means

A pass says that the recorded IDs under the recorded mask are exactly the declared
labels. With `predicted_from` it also says that each label was scored at the position of
the token before it, and with `target_ids` that each label is the recorded token. With
`target_ids` alone, a label scored against its own position passes. The check reads no
gradient. A mask recorded upstream of the last filter, or an ID array sliced differently
from the logits, passes for a loss that does something else.

The weight of each label is the subject of
[`rollout.check_loss`](robotics.md#trace-padding-through-each-loss). Whether packed
sequences can attend to each other, the loss formula and the pairs of a preference loss
such as DPO are outside this check.

## Tested against upstream code

The [SFT tests](../tests/test_trl_sft.py) train TRL's real `SFTTrainer` for one epoch on
CPU and read the input IDs and the labels where its model receives them. They run in the
locked TRL lane with TRL 1.20.0.

| Dataset and settings | Result |
|---|---|
| Assistant tokens marked, padded or packed with the default strategy, with and without a tool call | PASS |
| The dataset also marks the tool result | `membership` and `allowed` FAIL at `sample=0 turn=3 offset=0..4` |
| `max_length=12` without packing | The cut labels are named until the record declares the limit |
| `max_length=5`, which leaves one conversation without an assistant token | That sample fails, declared or not |
| Every token marked, `packing_strategy="wrapped"` | The first token of a sample is predicted from the sample packed before it |

Changing one label or one input at a time moves the loss of that trainer exactly where
the record says.

Two lanes of [the compatibility script](../scripts/compat.py) run fixed upstream bugs.
TRL before 0.20.0 [dropped the assistant mask when it packed a dataset](https://github.com/huggingface/trl/pull/3749).
On TRL 0.19.1 the same three conversations pass without packing. With packing, the 19
system, user and tool tokens that have an input become labels, and the first token of
two conversations is predicted from another conversation. `allowed` passes, because the
dataset marked the right tokens.

```bash
python scripts/compat.py trl-0.19.1-packing
```

verl's Megatron actor masked its policy loss with the attention mask until
[verl #2543](https://github.com/verl-project/verl/pull/2543). The
[verl tests](../tests/compat/test_verl_tools.py) run the tool agent loop, its padding and
the slices of that loss from the fix commit and from its parent. A scripted model and
tool emit the tokens. All 144 layouts with a tool call fail on the parent, at the turn
of the tool result, and pass after the fix. The 48 layouts without a tool call pass on
both. A response cut at the length limit is reported until the record declares it.

```bash
python scripts/compat.py verl_tools
```

## Run the examples

```bash
python examples/supervision/tool_tokens.py
```

```text
Tool call  attention mask  FAIL
Tool call  response mask   PASS
No tool    attention mask  PASS
No tool    response mask   PASS
FAIL [policy, train_on=generated, samples=2]
  FAIL membership sample=0 turn=2 offset=0..5 expected=0 observed=6 delta=+6 extra uses, source=tool
  note: 6 extra and 0 missing labels. Extra by source: tool 6.
  coverage: membership=FAIL label_alignment=PASS allowed=NOT_CHECKED visible=NOT_CHECKED
  next: Record the label IDs and the mask where this loss is reduced, after its last filter.
The response mask alone: allowed=PASS membership=UNKNOWN
```

The [standard-library example](../examples/supervision/tool_tokens.py) pads two rollouts
into one batch. A policy loss that keeps every attended token after the prompt also
trains on the tool result. The rollout without a tool call cannot show the difference.

The [TRL example](../examples/supervision/trl_sft.py) needs the TRL environment of
[the first-rollout demos](README.md#trl).

```bash
.venv-trl/bin/python examples/supervision/trl_sft.py
```

```text
TRL 1.20.0
Padded rows              PASS
Packed rows              PASS
Tool result in the mask  FAIL
FAIL [sft, train_on=assistant, samples=3]
  FAIL membership sample=0 turn=3 offset=0..4 expected=0 observed=5 delta=+5 extra uses, source=tool
  FAIL allowed sample=0 turn=3 offset=0..4 expected=0 observed=5 delta=+5 extra uses, source=tool
  note: 5 extra and 0 missing labels. Extra by source: tool 5.
  coverage: membership=FAIL label_alignment=PASS allowed=FAIL visible=NOT_CHECKED
  next: Record the label IDs and the mask where this loss is reduced, after its last filter.
Changing one label or one input moves the loss where the record says: True
```
