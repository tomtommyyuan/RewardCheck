# How RewardCheck checks a training signal

RewardCheck compares a trainer's actual inputs with a relation that can be computed independently. A programmer supplies a short simulation, a batch of text and a grader, or [arrays from another training loop](frameworks.md). The two checks share a [report](../src/rewardcheck/report.py) and use different evidence.

## PPO and A2C

The [SB3 adapter](../src/rewardcheck/sb3.py) asks a factory for a fresh model. It runs the configured rollout with the supplied callbacks followed by an observer. At the end of the rollout, before environment cleanup, the observer compares each stored advantage with a local prediction.

```text
expected[t] = reward[t] - value[t]
            + gamma * keep[t] * (value[t+1] + lambda * advantage[t+1])
```

The [numerical check](../src/rewardcheck/gae.py) runs separately for each environment. The next episode's start flag determines whether to keep the future contribution. At the final step, the observer uses the actual final done flag and bootstrap value, and takes the following advantage to be zero. It uses the reward already stored by SB3, including any timeout adjustment.

Using the stored next advantage localizes a late reward edit. Changing only the reward at step 6 leaves all the other local equations intact. A mismatch can also come from changed values or episode flags. The report identifies the contradiction. Inspect the surrounding inputs before attributing it to a callback.

The comparison has a minimum absolute tolerance of 1e-5 and scales its float32 rounding allowance with the largest contribution. The array check returns UNKNOWN when rounding exceeds 0.1% of the largest relevant absolute reward, floored at one. With `truncation="zero"`, the target at the time limit is zero and the check uses the absolute tolerance alone. The reward at that step cannot relax checks at other steps. The [first-minibatch test](../tests/test_sb3_minibatch.py) separately follows a controlled example past this boundary. The public check stops at the rollout callback.

## GRPO

The [TRL adapter](../src/rewardcheck/trl.py) uses a [tiny local trainer](../src/rewardcheck/_runner.py) with fixed answers. TRL calls the actual scoring functions and prepares the batch. RewardCheck records each grader's scores, then independently decodes the prompt and answer tokens with their masks at the first loss entry. Matching the two by text allows whole rows to move. Two identical answers under one prompt cannot be distinguished.

From TRL 1.6.0, a row with every score missing is excluded from group statistics and its expected advantage is zero. A finite score from a zero-weight metric can make the row eligible. On eligible rows the trainer sums the weighted scores, counting missing terms as zero. The default weight is one. A zero-weight monitor changes eligibility only when every primary scorer abstains. The [independent calculation](../src/rewardcheck/grpo.py) centers those values within the group.

```text
none     expected = score - mean
group    expected = (score - mean) / (group_sample_std + 1e-4)
batch    expected = (score - mean) / (batch_sample_std + 1e-4)
```

The minimum absolute comparison tolerance is 2e-6. The comparison accounts for float32 rounding in the weighted sum. A group with too few scores or insufficient numerical separation cannot establish the relationship. Two optional declarations add checks.

- `monitor_only` repeats the fixed rollout with one additional metric weighted at zero. Matched initial parameters, texts and primary scores allow a comparison. The report distinguishes inferred eligibility changes from observed advantage changes.
- `prefer=(prompt, i, j)` requires the primary score for answer i to exceed the score for j. An exact tie fails. A missing score or a gap below numerical resolution gives UNKNOWN. With no declared preference, a mathematically consistent reversed grader can pass.

## Stored arrays

The [array checks](frameworks.md) run without starting a trainer. For GAE, the next valid step can skip padding. The bootstrap value at a timeout can differ from the value of the first observation after a reset.

For group baselines, every scored row contributes to its group statistics. Only visible response tokens supply evidence about stored advantages. A group must have a visible contrast large enough to resolve before it can establish a pass. With leave-one-out scaling, each response uses the spread of the other scores. If those scores are identical, the raw difference is kept.

## Stopping and interpretation

The selected checks must all pass. An execution ERROR takes priority over a measured FAIL, which takes priority over UNKNOWN. An empty report cannot pass. Each adapter interrupts the run at its own boundary, guards optimizer steps and compares parameter digests. A broken observer can allow gradient computation before the step guard fires. Use trusted code in a dedicated process. User callbacks still run and may have external effects.

[Runnable examples](../examples) · [Validation](validation/README.md) · [CPU timings](benchmarks/README.md)
