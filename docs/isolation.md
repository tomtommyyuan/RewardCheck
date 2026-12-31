# Does one sample affect the next?

Run the same frozen scorer on A followed by B twice. Then replace A with an
equal-length A′. For independent samples, the scores on B should stay fixed.
This checks one pair of sequences in a single implementation.

## A small recurrent example

```python
from rewardcheck import isolation


def evaluate(frames, starts):
    values = []
    state = 0
    for step, frame in enumerate(frames):
        if step in starts:
            state = 0
        state += frame
        values.append(state)
    return values


def forward(prefix, target):
    frames = prefix + target
    n = len(prefix)
    values = evaluate(frames, starts={0, n})
    return isolation.Capture(
        prefix=frames[:n],
        target=frames[n:],
        ids=[40, 41],
        positions=[0, 1],
        outputs=values[n:],
        context="accumulator/v1/zero-start",
    )


report = isolation.check(
    run=forward,
    prefix=[2, 3],
    alternate_prefix=[2, 5],
    target=[1, 4],
    boundary="independent",
)
report.assert_ok(require=("control", "intervention", "target_isolation"))
```

Change `starts` to `{0}` to drop the episode reset. The assertion identifies the
first affected value in B, even when the model returns rows out of order.

```text
FAIL target_isolation id=40 position=0 expected=6 observed=8 delta=+2 changed after prefix replacement
```

## Connect a fixture

Use a trusted forward-only fixture. Restore its weights, RNG and initial state
before **each complete run**. Let your trainer handle packing or resets *between*
A and B. Clearing its memory from the probe would hide a missing reset.
The callback executes in your process and remains responsible for keeping the
model frozen and avoiding optimizer steps.

- Record the actual active prefix and target inputs after truncation and packing.
  Supply nonempty rectangular numeric arrays with one row per token or step.
- Give each target row a unique integer ID or `(worker, env, episode, step)`
  tuple of integers. Supply its actual token position or episode step as a
  distinct nonnegative integer. Capture the corresponding scalar log probability,
  value or vector of action scores in `outputs`.
- Bind `context` to the model snapshot, settings and intended initial conditions
  with a stable nonempty string. The checker compares these tags for equality.
  A tag alone cannot establish that the weights stayed fixed.

`control` checks repeatability. `intervention` requires a changed effective prefix
of the same shape with matching target inputs, positions and context. If a change
was truncated away, the controls disagree, or the target moved, isolation is
`UNKNOWN`. For `target_isolation` each output component must agree with both
controls under `math.isclose` (defaults `atol=1e-6`, `rtol=1e-5`). A difference
from both fails at the first affected position. Agreement with only one is
inconclusive. Use `boundary="continuation"` when a rollout ends mid-episode and
memory can persist. That tests the first two checks and leaves `target_isolation`
as `NOT_CHECKED`.

The [TRL example](../tests/test_isolation.py) scores a padding-free batch with
a tiny GPT-2 and injects a flat attention mask. The [RSL-RL example](../tests/compat/test_rsl_rl.py)
drops a done flag before PPO processes the step and checks the recurrent critic.
Run them in the corresponding [trainer environments](../CONTRIBUTING.md).

```bash
python -m pytest -m trl tests/test_isolation.py -k packed_attention
python -m pytest -m compat tests/compat/test_rsl_rl.py -k gru_values
```
