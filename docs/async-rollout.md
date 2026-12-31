# Trace asynchronous rollouts across updates and restarts

A continuation can use new weights while the first tokens still belong to an older
policy. A request can also be retried several times but reach just one learner update.
These are separate questions. Use a stable, non-sensitive request ID (the response
key in a [parity trace](parity.md)) and a distinct attempt ID for each retry.

## Check the spans at each use

Record each generation call's half-open offsets in the **full output**, excluding
the prompt and padding. Keep earlier spans when appending a continuation. Record
the accepted attempt and actual length separately at the learner. A response may
appear in several updates. Give each use its own row.

```python
from rewardcheck import async_rollout as ar

spans = [
    ar.Span("r7", 1, 0, 3, "v10", ready=10),
    ar.Span("r7", 1, 3, 5, "v11", ready=11),
]
published = {"v10": 10, "v11": 11}
uses = [ar.Use("r7", 1, step=11, length=5)]
ar.check_versions(spans, published, uses, max_age=1).assert_ok(
    require=("intervals", "age", "availability")
)

later = ar.Use("r7", 1, step=12, length=5)
report = ar.check_versions(spans, published, [later], max_age=1)
print(report.findings[0])
```

```text
FAIL age request=r7 attempt=1 step=12 token=0 version=v10 expected=1 observed=2 delta=+1 stale version
```

The last two tokens still meet the age limit at step 12. The first three do not.

- `intervals` sorts the spans of each consumed attempt and checks coverage from zero
  through the learner's length. Gaps, overlaps and the wrong end offset fail. A
  span with a missing attempt ID can leave a gap unresolved in that request.
  Known overlaps and out-of-range offsets still fail, as do gaps in unrelated
  requests. Other attempts can remain in flight.
- `age` measures the learner step minus the version's publication step for each
  span. Both zero and `max_age` are allowed. Future versions fail. Missing clocks
  yield `UNKNOWN` and cannot hide a stale span elsewhere.
- `availability` checks that each span became ready between publication and use.
  Record `ready` on the same learner clock. Omitting all ready steps leaves this
  check `NOT_CHECKED`. A missing learner step leaves age unknown, but a ready
  step before publication still fails. A use before readiness also fails when
  the publication step is missing.

Use nonempty string or integer IDs and nonnegative integer steps. The check trusts
the recorded labels. It cannot establish which weights or KV cache were resident.
For numerical parity, each segment needs its matching frozen scoring snapshot.

## Reconcile a restored checkpoint

Save an independent manifest of **all** requests before restoring the queue. A
manifest reconstructed from surviving work can hide a lost request. Keep the
checkpoint's last committed learner step and collect the complete commit log
through the end of the planned work.

```python
from rewardcheck import async_rollout as ar

plan = [
    ar.Work("r6", "committed", 1, updates=(10,)),
    ar.Work("r7", "retained", 1),
    ar.Work("r8", "regenerate", 1),
    ar.Work("r9", "discardable", 1),
]
events = [
    ar.Event("r8", 2, kind="attempt"),
    ar.Event("r8", 3, kind="attempt"),
    ar.Event("r7", 1, update=11),
    ar.Event("r8", 3, update=12),
]
report = ar.check_resume(plan, events, reuse=1, checkpoint_step=10)
report.assert_ok(require=("membership", "attempts", "commits", "boundary"))
assert ar.check_resume(plan, events[:-1]).coverage["membership"] == "FAIL"
```

| Checkpoint state | What must happen |
|---|---|
| `committed` | Include the previously committed update IDs. They count toward the reuse limit. No further use is required. |
| `retained` | Consume the saved buffered or in-flight attempt at least once. If it was already used and is still due another update, include the earlier update IDs. |
| `regenerate` | Consume a new attempt. Keep the cancelled attempt ID in the manifest. |
| `discardable` | Drop this request or consume the saved attempt. |

`membership` finds missing and unplanned requests. `attempts` checks the identity of
the committed work. Supply all retry IDs for a regenerated request or omit its
attempt log. Give each retry a fresh ID within its request. Repeating an ID
makes `attempts` inconclusive because the event could be a duplicate log entry.
Missing retry IDs also give `UNKNOWN` for attempts. A successful commit is still
counted once, and missing commits remain visible in a complete commit log.

`commits` caps total uses at `reuse` per request, including previous commits.
Each use requires a distinct update and the same accepted attempt.
`boundary` requires checkpoint updates at or before `checkpoint_step` and restored
commits strictly after it. Omit that argument to leave this comparison unchecked.

Pass `None` for a missing manifest or event log. An empty list declares a complete,
empty record. Without a manifest, duplicate commits can still fail, while omissions
remain unknown. Run each restore of the same checkpoint against the original plan.

[The PyTorch example](../examples/async_rollout.py) generates a continuation after
an intervening update, serializes a buffered response and restores it into a fresh
CPU learner. Run `python examples/async_rollout.py` in a PyTorch environment with
RewardCheck installed. The example models the event order in one process. The
offline checks and both snippets above require only the standard library.
