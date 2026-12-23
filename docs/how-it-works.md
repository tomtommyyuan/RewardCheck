# How RewardCheck checks a training signal

RewardCheck compares a trainer's actual inputs with a relation that can be computed independently. A programmer supplies a short simulation or a batch of text and a grader. The two checks share a [report](../src/rewardcheck/report.py) and use different evidence.

## PPO and A2C

The [SB3 adapter](../src/rewardcheck/sb3.py) asks a factory for a fresh model. It runs the configured rollout with the supplied callbacks followed by an observer. At the end of the rollout, before environment cleanup, the observer compares each stored advantage with a local prediction.

```text
expected[t] = reward[t] - value[t]
            + gamma * keep[t] * (value[t+1] + lambda * advantage[t+1])
```

The [numerical check](../src/rewardcheck/gae.py) runs separately for each environment. The next episode's start flag determines whether to keep the future contribution. At the final step, the observer uses the actual final done flag and bootstrap value, and takes the following advantage to be zero. It uses the reward already stored by SB3, including any timeout adjustment.

Using the stored next advantage localizes a late reward edit. Changing only the reward at step 6 leaves all the other local equations intact. A mismatch can also come from changed values or episode flags. The report identifies the contradiction. Inspect the surrounding inputs before attributing it to a callback.

The comparison has a minimum absolute tolerance of 1e-5 and scales its float32 rounding allowance with the largest contribution. If the required tolerance exceeds 1e-3 the result is UNKNOWN. The [first-minibatch test](../tests/test_sb3_minibatch.py) separately follows a controlled example past this boundary. The public check stops at the rollout callback.

## GRPO

The [TRL adapter](../src/rewardcheck/trl.py) uses a [tiny local trainer](../src/rewardcheck/_runner.py) with fixed answers. TRL calls the actual scoring functions and prepares the batch. RewardCheck records each grader's scores, then independently decodes the prompt and answer tokens with their masks at the first loss entry. Matching the two by text allows whole rows to move. Two identical answers under one prompt cannot be distinguished.

In the supported configuration, a row with every score missing is excluded from group statistics and its expected advantage is zero. A finite score from a zero-weight metric can make the row eligible. On eligible rows the primary score contributes with weight one, with a missing primary contributing zero. The [independent calculation](../src/rewardcheck/grpo.py) centers those values within the group.

```text
none     expected = score - mean
group    expected = (score - mean) / (sample_standard_deviation + 1e-4)
```

The absolute comparison tolerance is 2e-6. A group with too few scores or insufficient numerical separation cannot establish the relationship. Two optional declarations add checks.

- `monitor_only` repeats the fixed rollout with one additional metric weighted at zero. Matched initial parameters, texts and primary scores allow a comparison. The report distinguishes inferred eligibility changes from observed advantage changes.
- `prefer=(prompt, i, j)` requires the primary score for answer i to exceed the score for j. An exact tie fails. A missing score or a gap below numerical resolution gives UNKNOWN. With no declared preference, a mathematically consistent reversed grader can pass.

## Stopping and interpretation

The selected checks must all pass. An execution ERROR takes priority over a measured FAIL, which takes priority over UNKNOWN. An empty report cannot pass. Each adapter interrupts the run at its own boundary, guards optimizer steps and compares parameter digests. A broken observer can allow gradient computation before the step guard fires. Use trusted code in a dedicated process. User callbacks still run and may have external effects.

[Runnable examples](../examples) · [Validation](validation/README.md) · [CPU timings](benchmarks/README.md)
