# Replay windows and Bellman targets

A timeout can leave the first frame of the next episode in a replay buffer. A target
computed from that frame can still satisfy the Bellman equation. Check the sampled
window against a collection log, then check the arithmetic at the loss.

## Trace each draw

Copy the next observation **before auto-reset**. For an auto-resetting vector environment,
read the final observation supplied with the transition. Keep the original termination
and truncation flags, environment, episode and step. Assign a stable integer action ID
or a `(worker, env, episode, step)` tuple as in [rollout](../src/rewardcheck/rollout.py).
Use one ID format per draw. With integer IDs, give each environment a globally unique
number across workers. With tuple IDs, keep the environment, episode and step in sync
with the collection event. A ring-buffer slot alone loses identity when overwritten.

```python
from rewardcheck import replay, td

events = [
    replay.Event(7, env=0, episode=5, step=8, terminated=False, truncated=False, successor=[0.1]),
    replay.Event(8, env=0, episode=5, step=9, terminated=False, truncated=True, successor=[0.3]),
    replay.Event(9, env=0, episode=6, step=0, terminated=True, truncated=False, successor=[1.1]),
]
draws = [
    replay.Draw([9], successor=[1.1]),
    replay.Draw([7, 8], successor=[0.3]),
    replay.Draw([7, 8], successor=[0.3]),
]
windows = replay.check_windows(events, draws, n_steps=3, expected_starts=[7, 7, 9])
windows.assert_ok(require=("continuity", "boundary", "successor", "counts"))
assert dict(windows.counts) == {7: 2, 9: 1}
```

Record the actual IDs after the replay gather and mask. Each draw contains exactly the
active steps for one target. Both termination and truncation end the window, even when
the learner bootstraps on timeouts. Otherwise a window has `n_steps` transitions.

A buffer can also cut a window at its write head, where the next step does not exist yet.
Stop the collection log when the batch is sampled and pass the newest stored transition of
each environment as `newest_ids`. In SB3 these are the actions at `buffer.pos - 1`.
Windows that stop there pass. Without `newest_ids`, a short window fails if the log
contains the next step of its episode and is otherwise `UNKNOWN`. Any other early stop fails.

- `continuity` checks step order within an episode and the maximum length.
- `boundary` checks environment, episode, stopping conditions and the worker in tuple IDs.
  Switching workers fails even when their local environment and episode numbers match.
  Mixing integer and tuple IDs leaves worker identity unknown. A missing step makes
  continuity uncertain, while a known change of environment still fails the boundary check.
- `successor` compares the two copies of the last transition's next observation exactly.
  Use numeric arrays or matching dictionaries of arrays in the same representation.
  Missing copies or shared mutable storage yield `UNKNOWN`. Copy both the dictionary
  and its mutable fields. Reusing the same dictionary is ambiguous even for immutable
  field values. Identical values cannot distinguish different frames with the same contents.
- `counts` compares start IDs including repeats, in any order, against an independent
  sampling plan. Omit `expected_starts` for unplanned draws. Counts are still listed,
  and that coverage entry is `NOT_CHECKED`.

Try replacing the second draw's successor with `[1.0]`. The report locates the
mismatch at `draw=1 offset=1 id=8`. Removing the collection-side copy instead gives
`successor=UNKNOWN`, which blocks `assert_ok`.

## Check the target at loss entry

For a window of length `k`, the expected scalar is the sum of `gamma**j * rewards[j]`
for `0 <= j < k`, plus `gamma**k * bootstrap` when `allowed` is true. Derive `allowed`
from the raw flags and the declared timeout policy independently of the trainer's mask.
Here a time limit permits bootstrapping and a true terminal transition forbids it.

```python
targets = td.check_arrays(
    rewards=[[4], [1, 2], [1, 2]],
    lengths=[1, 2, 2],
    bootstrap=[None, 8, 8],
    allowed=[False, True, True],
    gamma=0.5,
    targets=[4, 4, 4],
    discounts=[0.5, 0.25, 0.25],
    coefficients=[0, 0.25, 0.25],
)
targets.assert_ok(require=("discount", "bootstrap_coefficient", "target"))
assert targets.deltas == (0, 0, 0)
```

Keep every column in draw order. Supply reward rows of varying lengths or right-pad
them. Only the first `lengths[i]` entries count. A nonfinite reward in that range fails
the target check even if the bootstrap rule is missing or the row ends early. Padding
after the active range is ignored. Flat rewards work for one-step targets.
Other vectors accept shapes `[draw]` and `[draw, 1]`. A missing bootstrap value is safe
when its coefficient is zero.

The default tolerance starts at `1e-5`. For large targets it follows the float32 rounding
of the discounted rewards and bootstrap, up to `1e-3`. A larger gap that rounding could
still explain is `UNKNOWN`, and anything beyond that fails. Pass `atol` or `rtol` to
apply exactly that limit with the rule of `math.isclose`. With `rtol` alone, `atol` stays `1e-5`.

Pass the recorded arrays themselves so that their precision stays visible. A target stored
in float16 or bfloat16 is too coarse to pass and gives `UNKNOWN`. Copy it before the cast.
Half-precision rewards or values from a critic under autocast can pass if they reproduce
a float32 target. In both cases, a gap larger than their rounding or a nonfinite value fails.

The result exposes expected `discounts`, expected masked `coefficients` and target
`deltas` (observed minus expected) by draw. Supply the actual pre-mask `discounts`
and final `coefficients` only when measured. Each omitted comparison stays
`NOT_CHECKED` even when the target matches. The scalar check takes frozen values as
given. Double DQN action selection, twin critics and entropy terms need separate evidence.

## Reproduce with SB3

[The pinned DQN test](../tests/test_dqn.py) traces the reward gather, active mask
and sampled successors on CPU. It captures the target entering the Huber loss and
interrupts training before the optimizer can step. It also replaces a timeout frame
with the next episode's first observation before sampling. The formula passes and
the successor check fails for that fault.

Run the first command in the base environment and the second in the
[SB3 environment](../CONTRIBUTING.md#run-a-trainer-in-isolation).

```bash
python -m pytest -q tests/test_replay.py tests/test_td.py
python -m pytest -q -m sb3 tests/test_dqn.py
```
