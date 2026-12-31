# Gradient accumulation and data-parallel reduction

One optimizer step often adds up several backward calls. Microbatches accumulate into
one gradient, and data-parallel ranks sum or average theirs. Every call divides by its
own count and multiplies by its own scale, so the weight a token or transition ends up
with depends on how the batch was cut. The loss value may not change at all.

`reduction.check_update` multiplies out what each backward call recorded and compares
every element's weight with the share that the declared reduction gives it.

## Check one update

```python
from rewardcheck import reduction

# Eight response tokens of one logical batch reach the optimizer as two microbatches.
# Each backward call takes a local mean and multiplies it by 1 / accumulation_steps.
report = reduction.check_update(
    expected_ids=range(8),
    reduction="token_mean",
    parts=[
        reduction.Part(ids=[1, 0], divisor=2, backward_scale=0.5),
        reduction.Part(ids=[2, 3, 4, 5, 6, 7], divisor=6, backward_scale=0.5),
    ],
    name="policy",
)
print(report)
```

```text
FAIL [policy, token_mean, parts=2, dp_reduce=sum, dp_size=1]
  FAIL effective_weights rank=0 part=0 id=1 expected=0.125 observed=0.25 delta=+0.125
  FAIL effective_weights rank=0 part=0 id=0 expected=0.125 observed=0.25 delta=+0.125
  FAIL effective_weights rank=0 part=1 id=2 expected=0.125 observed=0.0833333 delta=-0.0416667
  FAIL effective_weights rank=0 part=1 id=3 expected=0.125 observed=0.0833333 delta=-0.0416667
  FAIL effective_weights rank=0 part=1 id=4 expected=0.125 observed=0.0833333 delta=-0.0416667
  FAIL effective_weights rank=0 part=1 id=5 expected=0.125 observed=0.0833333 delta=-0.0416667
  FAIL effective_weights rank=0 part=1 id=6 expected=0.125 observed=0.0833333 delta=-0.0416667
  FAIL effective_weights rank=0 part=1 id=7 expected=0.125 observed=0.0833333 delta=-0.0416667
  note: 2 heavier and 6 lighter than declared. Check backward_scale and divisor against the active elements of this update.
  coverage: membership=PASS effective_weights=FAIL
  next: Read each part's divisor and backward scale where the loss is reduced.
```

The findings follow the order in which the tokens were consumed, and `part` is the
index of the record in `parts`. A token of the short microbatch carries
1/4 and a token of the long one 1/12. A token mean gives each of the eight 1/8. Scale
the two local means by their share of the tokens, 2/8 and 6/8, and the same call passes.
In a test, require both checks so that missing evidence blocks as well.

```python
report.assert_ok(require=("membership", "effective_weights"))
```

## Declare the intended reduction

Check one loss component per call. A policy loss, a value loss and a KL term can each
reduce differently. Put the component and the update index in `name`.

Build `expected_ids` from the raw samples, before the trainer selects anything. An ID
is an integer or a Python tuple `(worker, env, episode, step)` of integers, as in
[`rollout`](robotics.md#trace-padding-through-each-loss). Repeat an ID once per
intended use, for example when a sample is drawn twice.

| `reduction` | Also pass | Share of one use |
|---|---|---|
| `"token_mean"` | | 1 / number of expected uses |
| `"sequence_mean"` | `groups`, one label per expected ID | 1 / (number of sequences × uses in the same sequence) |
| `"fixed"` | `expected_denominator` | 1 / `expected_denominator` |

`expected_weights` multiplies each share by a fixed weight per expected ID. A plain sum
is `fixed` with a denominator of 1. A weighted mean that divides by the total weight is
`fixed` with that total. `sequence_mean` counts only the sequences that have an element.
If the loss also divides by empty sequences, declare `fixed` with the batch size and
`expected_weights` of one over each sequence length.

Derive these numbers from the logical batch. A divisor copied from the trainer's own log
repeats the trainer's mistake.

## Record each backward call

Create one `Part` for each backward call that contributes to this optimizer step.

| Field | What to read |
|---|---|
| `ids` | The elements left after the loss made its last selection, in any order. A mask from the collator is not enough. |
| `divisor` | The number the local reduction divided by. `mask.sum()` for a masked mean, the element count for `.mean()`, 1 for a sum. |
| `backward_scale` | Every other factor on the loss before `backward`, such as `1 / accumulation_steps`. Default 1. |
| `weights` | A fixed multiplier per ID inside the reduction, such as an importance weight that does not depend on the model. Default 1. |
| `rank` | The data-parallel rank that ran the call. Default 0. |

Each recorded use carries `weight * backward_scale / divisor`. Averaging over ranks
divides that by `dp_size`. A part that kept nothing needs no divisor. If the code
skipped its reduction, leave `divisor` out, because a recorded divisor of zero fails.

Leave out the factor of an AMP gradient scaler, because `scaler.step` divides it out
before the update. Leave out the coefficient of this component in the total loss too,
or declare it on both sides with `expected_weights`. Gradient clipping before the step
rescales every element alike and is not part of this check.

The loop below trains on one sample per microbatch. Two padded samples hold two and six
response tokens.

```python
import torch

from rewardcheck import reduction

torch.manual_seed(0)
width, steps = 6, 2
lengths = torch.tensor([2, 6])  # response tokens of each sample, from the raw data
expected = [sample * width + t for sample, n in enumerate(lengths.tolist()) for t in range(n)]

model = torch.nn.Linear(3, 1)
features, targets = torch.randn(2, width, 3), torch.randn(2, width)
position = torch.arange(width)
probe = torch.zeros(2, width, requires_grad=True)  # optional, see the last section

recorded, measured = [], []
for sample in range(2):
    losses = (model(features[sample]).squeeze(-1) - targets[sample]) ** 2 + probe[sample]
    kept = position < lengths[sample]  # the last selection this loss makes
    divisor = kept.sum()  # what the masked mean divides by
    scale = 1 / steps  # every other factor on the loss
    (scale * (losses * kept).sum() / divisor).backward()
    ids = (sample * width + position)[kept]
    recorded.append(reduction.Part(ids=ids, divisor=divisor, backward_scale=scale))
    measured.append(reduction.Part(ids=ids, divisor=1, weights=probe.grad[sample][kept]))

target = {"expected_ids": expected, "reduction": "token_mean", "name": "policy"}
report = reduction.check_update(**target, parts=recorded)
assert report.coverage == {"membership": "PASS", "effective_weights": "FAIL"}
print(report.findings[1])
```

```text
FAIL effective_weights rank=0 part=0 id=0 expected=0.125 observed=0.25 delta=+0.125
```

Replace the scale with `divisor / lengths.sum()`, the share of this update's active
tokens, and the report passes.

## Sum or average over ranks

Pass the number of data-parallel ranks as `dp_size`. Use `dp_reduce="mean"` when their
gradients are averaged, as `torch.nn.parallel.DistributedDataParallel` does, and `"sum"`
when they are added. Every rank records its own parts with its `rank`.

```python
from rewardcheck import reduction

# Two ranks hold two and six tokens. Each takes a local mean, then the gradients are averaged.
target = {"expected_ids": range(8), "reduction": "token_mean", "dp_size": 2, "dp_reduce": "mean"}
local_mean = [
    reduction.Part(ids=[0, 1], divisor=2, rank=0),
    reduction.Part(ids=[2, 3, 4, 5, 6, 7], divisor=6, rank=1),
]
report = reduction.check_update(**target, parts=local_mean)
assert report.coverage["effective_weights"] == "FAIL"  # 1/4 on rank 0 and 1/12 on rank 1

# Scale each local mean by dp_size * local tokens / all tokens.
by_share = [
    reduction.Part(ids=[0, 1], divisor=2, backward_scale=2 * 2 / 8, rank=0),
    reduction.Part(ids=[2, 3, 4, 5, 6, 7], divisor=6, backward_scale=2 * 6 / 8, rank=1),
]
reduction.check_update(**target, parts=by_share).assert_ok(require=("membership",))

# Rank 1 sent no record. Nothing shows whether it was idle or unlogged.
unseen = reduction.check_update(**target, parts=by_share[:1])
assert unseen.coverage == {"membership": "UNKNOWN", "effective_weights": "UNKNOWN"}
idle = reduction.check_update(**target, parts=[by_share[0], reduction.Part(ids=(), rank=1)])
assert idle.coverage["membership"] == "FAIL"  # a complete log without six expected tokens
```

Every rank from 0 to `dp_size - 1` needs a part. A rank whose mask left nothing still
records `Part(ids=(), rank=r)`. Only then is the log complete, and an expected ID that
no rank consumed fails.

## Read the result

| What the records show | Result |
|---|---|
| Every use is recorded and carries its declared share | PASS |
| A use carries a different weight | `effective_weights` FAIL at its rank, part and ID |
| A complete record uses an ID more or less often than expected | `membership` FAIL, with the parts that consumed an extra use |
| A divisor of zero or less, or a recorded number that is not finite | `effective_weights` FAIL at that part |
| A rank without a part, an invalid rank or IDs that cannot be read | `membership` UNKNOWN |
| A missing divisor, scale or weight | `effective_weights` UNKNOWN at that part |
| Expected and consumed IDs share storage | `membership` UNKNOWN |
| Nothing expected and nothing consumed | UNKNOWN for both |
| A reduction, tolerance or data-parallel setting that cannot be used | UNKNOWN |

Missing evidence never hides a known contradiction. If one rank is unlogged and a
recorded rank overweights its tokens, `effective_weights` still fails.

Weights are products and quotients of floats. They are compared with `math.isclose` and
`rtol=1e-9` by default, which accepts the rounding of `(3 / 5) / 3` against `1 / 5` and
still catches one extra token in a divisor of a million. Use `rtol=1e-6` for numbers
read from float32 tensors. That tolerance cannot see one extra element among a million.
Pass `rtol=0` for exact equality.

## What a pass means

A pass says that the recorded IDs, divisors and scales multiply out to the declared
shares for this update. It reads no gradient. The records can be right while the code
does something else, for example when a rank never joins the gradient averaging. The
loss formula, weights that depend on the model output, clipping, the optimizer and
every other update are outside the check.

To measure the weights instead of reading them, add a zero tensor with
`requires_grad=True` to the per-element losses before the reduction, as `probe` does in
the loop above. After `backward`, its gradient holds the weight of every element,
whatever the code divided or multiplied by. Pass it as `weights` with `divisor=1`.

```python
by_probe = reduction.check_update(**target, parts=measured, rtol=1e-6)
assert by_probe.coverage == report.coverage
```

Float32 gradients need `rtol=1e-6`. An AMP gradient scaler multiplies the probe's
gradient as well, so divide it by `scaler.get_scale()` before the scaler updates.
`DistributedDataParallel` averages only the parameters of the module it wraps. Register
the probe there to see the weight after averaging.

The [backward tests](../tests/compat/test_backward.py) run both routes with PyTorch
2.16.0 on CPU. They cover two accumulated microbatches and two Gloo processes whose
gradients `DistributedDataParallel` averages. With the scale repaired, records and
probes pass and the gradient equals that of one batch of eight tokens. With a model
that was never wrapped, the records still pass. The probes fail and show each rank
stepping on its own tokens at twice their share.

```bash
python scripts/compat.py backward
```

## Run the example

```bash
python examples/reduction/uneven_microbatches.py
```

```text
Group baseline PASS, each microbatch alone PASS
Equal split    loss +0.000000   d loss / d theta +0.500000   FAIL
8 of 8 tokens carry a different weight. First one follows.
FAIL effective_weights rank=0 part=0 id=0 expected=0.125 observed=0.25 delta=+0.125
Token share    loss +0.000000   d loss / d theta -0.250000   PASS
One batch of eight tokens gives d loss / d theta -0.250000.
```

In the [standard-library example](../examples/reduction/uneven_microbatches.py), two
prompts have two and six one-token answers. Advantages sum to zero within each prompt.
The group baseline passes, each microbatch alone passes `rollout.check_loss` and the
loss is zero for both scalings. Only the derivative with respect to the policy's one
parameter differs, and its sign flips.
