# Check a reference policy and its cache

A trainer can compute the right loss using the wrong reference. For example, an adapter
initializer may change the base weights. To check a frozen reference, save a separate
copy **before initialization**, score fixed probes on it, then compare against trainer
reads at initialization and after actor updates. Keep the sampler and old policy separate.

## Three comparisons on the same probes

```python
from dataclasses import replace
from rewardcheck import reference
from rewardcheck.reference import Probe, Score

# One prompt token followed by two completion tokens, including EOS.
c = Probe((9, 8, 1), (0, 1, 2), (False, True, True), "chat-v2", "raw", "ref-0", 42, "chosen")
r = replace(c, tokens=(9, 6, 1), side="rejected")
probes = {2: c, 7: r}

# Synthetic captures. In a trainer, record the actual binding at each stage.
expected = {2: Score(c, [0, -1, -2], "original"), 7: Score(r, [0, -3, -1], "original")}
cached = {2: Score(c, -3, "cache-17"), 7: Score(r, -4, "cache-17")}
observed = {7: Score(r, -4, "cache-17"), 2: Score(c, -3, "cache-17")}

report = reference.check_scores(probes, expected, observed, cached=cached)
report.assert_ok(require=("reference", "cache", "cache_read"))

swapped = {2: observed[7], 7: observed[2]}
fault = reference.check_scores(probes, expected, swapped, cached=cached)
assert fault.coverage["cache"] == "PASS"  # cache writes still match the baseline
assert fault.coverage["reference"] == fault.coverage["cache_read"] == "FAIL"
print(fault)
```

| Coverage | Evidence |
|---|---|
| `reference` | Independent baseline vs. trainer reads at the loss |
| `cache` | Independent baseline vs. stored rows |
| `cache_read` | Stored rows vs. trainer reads, even if the baseline is missing |

Key every mapping by the **requested** nonnegative integer probe ID. Preserve that key
even if the wrong row comes back. Save the actual unpadded tokens, positions, Boolean
target mask, template, scoring configuration and weight version in the retrieved row.
Include any attention settings and score transforms in the configuration. Keep the
metadata from the cache write alongside each value. Filling in the requested metadata
at lookup can hide a stale row. Omit `pair_id` and `side` outside preference training.

A vector holds one log probability per input token, aligned to the target after causal
shift. Only selected tokens are compared. A scalar declares a masked sum. If either
capture is scalar, only the sum can be checked. A pass covers these probes at the supplied
precision and tolerance.

The default absolute tolerance is `1e-5` per token. Adding many tokens in float32 loses
more, so a sum may differ by the rounding expected for its size and length, up to `1e-3`.
A larger gap that rounding could still explain is `UNKNOWN`. Beyond that it fails.
Record per-token vectors on both sides to keep the strict limit for long completions.
Pass `atol` to apply one fixed limit instead, for example when two forward passes with
different padding are expected to disagree by more.

Pass the recorded tensors themselves so that their precision stays visible. Scores stored
in float16 or bfloat16 are too coarse to pass against another capture and give `UNKNOWN`,
while a gap larger than their rounding still fails. `cache_read` compares two copies of one
stored number, which can match exactly in any format.

Use the **same** `source` tag for every copy of a capture. The independent baseline
must have distinct sources and storage from **all** trainer reads and cache writes,
even under different probe IDs. Reuse makes `reference` inconclusive. A separate
cache write can still be checked against the baseline if only the trainer read
shares its source or storage. Tags depend on the collector. A label cannot prove
where a score came from.

Cache writes and reads can share a source tag. Save a separate snapshot at write
time, for example with `scores.copy()` for a list of numbers or
`scores.detach().clone()` for a tensor. If reads and writes share mutable score
storage, the original values can be overwritten. Both `cache` and `cache_read`
then lack evidence for a pass. The current read can still match the independent
baseline. Omitting `cached` leaves both cache checks `NOT_CHECKED`.

`cache_read` compares the actual write and read bindings and scores. Reading a
stale row exactly as written can pass this comparison while `cache` and
`reference` fail. Missing fields or an empty mask yield `UNKNOWN` unless known
evidence conflicts. For example, a wrong version still fails if the scoring
configuration is missing.

## Moving references

`policy="frozen"` requires one reference version. For `"periodic"` or `"ema"`, record a
distinct probe ID per observation and supply independently scored reference snapshots
at the expected versions. Reconstruct the snapshots from the declared update rule.
For example, sync every second step or update each parameter as
`w_ref = 0.75 * w_ref + 0.25 * w_actor`, then score the updated model.
Averaging log probabilities changes the result. The [snapshot test](../tests/test_reference.py)
demonstrates both rules. The checker verifies the recorded versions and scores. The
caller supplies the schedule and independent parameter reconstruction.

## Check the standard sigmoid DPO loss

Using the healthy reads above, the actor's chosen minus rejected sum is 3 and the
reference gap is 1. The unscaled margin is 2. With `beta=0.5`, the loss is
`-log(sigmoid(1))`.

```python
actor = {
    2: Score(replace(c, version="actor-1"), [0, -1, -1], "actor"),
    7: Score(replace(r, version="actor-1"), [0, -3, -2], "actor"),
}
reference.check_dpo(
    probes, actor, observed, beta=0.5, margins={42: 2}, losses={42: 0.31326169}
).assert_ok(require=("pairs", "margin", "loss"))
```

Use one chosen and one rejected probe per pair. Supply losses before reduction and
optional unscaled margins by pair ID. Each side must use the declared completion
mask. The check uses the scores consumed by the trainer. Run `check_scores` as well
to verify reference identity. Length normalization and other DPO variants are outside
this formula.

A margin near zero can be the difference of large scores, so its default tolerance follows
the scores and their differences, from `1e-5` up to `1e-3`. Capture the exact sums that
enter the loss. A sum added up again elsewhere can differ in its last digits and leaves
small gaps `UNKNOWN`.

The [CPU test](../tests/test_reference_trl.py) runs a one-pair TRL DPO trainer with a
precomputed cache. It scores an independent model, takes an SGD step on the disposable
actor, then swaps the cache lookup. The trainer metrics are per-pair values here
because the batch has exactly one pair. In the [locked TRL environment](../CONTRIBUTING.md#run-a-trainer-in-isolation),
run `python -m pytest -q -m trl tests/test_reference_trl.py`.
