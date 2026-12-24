# How RewardCheck checks a training signal

[Quickstart](../README.md#quickstart) · [Trainer examples](README.md) · [Find your trainer](frameworks.md) · [Validation](validation/README.md) · [Run the upstream tests](../CONTRIBUTING.md#check-against-upstream-code)

RewardCheck compares stored advantages with an independent calculation from the trainer's inputs. It needs neither the best action in a simulation nor the correct answer to a prompt.

| Check | Evidence | Where it stops |
|---|---|---|
| [SB3 rollout](#ppo-and-a2c) | Rewards, values, episode flags and raw advantages | After your rollout-end callbacks |
| [TRL replay](#grpo) | Grader scores and independently decoded loss inputs | First entry to `compute_loss` |
| [Stored arrays](#stored-arrays) | A snapshot and your declared estimator settings | The batch you provide |

## PPO and A2C

The [SB3 adapter](../src/rewardcheck/sb3.py) runs one rollout on a fresh model from your factory. It records the final done flags and bootstrap values when SB3 computes returns. After your callbacks run, an observer checks each stored advantage against its neighbors in the same environment.

```text
expected[t] = reward[t] - value[t]
            + gamma * keep[t] * (value[t+1] + lambda * advantage[t+1])
```

`keep[t]` is zero if the next step starts a new episode and one otherwise. At the end of the rollout, the [GAE check](../src/rewardcheck/gae.py) uses the recorded final flags and values, with zero for the next advantage. It reads SB3's stored reward, including any timeout adjustment.

**Why use the stored next advantage?** If a callback changes only the reward at step 6, only the equation at step 6 breaks. Recomputing the entire rollout backwards could spread that discrepancy to earlier steps. A failure identifies an inconsistent equation. Inspect nearby values and episode flags as well as the reward to find the cause.

The check allows at least `1e-5` absolute error and scales the float32 rounding allowance with the largest contribution. If that allowance exceeds the [reward-dependent limit](#stored-arrays), the SB3 check reports **UNKNOWN** at that coordinate. A separate [first-minibatch test](../tests/test_sb3_minibatch.py) follows a controlled example beyond the public observer.

## GRPO

The [TRL adapter](../src/rewardcheck/trl.py) feeds fixed answers through a [small CPU trainer](../src/rewardcheck/_runner.py). It records each scorer's outputs, then independently decodes prompt and answer tokens using their masks at the first loss call. Matching by prompt and answer text preserves identity when rows move. Repeated answers under the same prompt are ambiguous.

The [independent calculation](../src/rewardcheck/grpo.py) follows the eligibility rule in the tested TRL releases starting at 1.6.0. A row with no scores is excluded from group statistics and should have zero advantage. On eligible rows, the trainer sums weighted scores, counting missing terms as zero. Weights default to one. A zero-weight metric can make a row eligible when all primary scorers abstain.

Every mode subtracts the **group mean**. Batch scaling changes only the divisor.

```text
none     expected = score - group_mean
group    expected = (score - group_mean) / (group_sample_std + 1e-4)
batch    expected = (score - group_mean) / (batch_sample_std + 1e-4)
```

The check allows at least `2e-6` absolute error and accounts for float32 rounding in the weighted sum. Each group needs at least two eligible, numerically distinguishable scores to pass.

Two optional checks test assumptions that the equations alone cannot establish.

- `monitor_only` repeats the rollout with an extra metric weighted at zero. RewardCheck matches initial parameters, texts and primary scores across runs. The report separates inferred eligibility changes from measured advantage changes.
- `prefer=(prompt, i, j)` requires answer `i` to score strictly above answer `j`. An exact tie fails. A missing score or a gap below numerical resolution gives **UNKNOWN**. Without a declared preference, a consistent but reversed grader can pass.

## Stored arrays

Both array checks run without starting a trainer. A mask has different effects in the two calculations.

- [GAE](frameworks.md#advantages-from-a-value-function) skips padding when looking for the next step. At a timeout, the bootstrap can come from the observation before reset. The rounding allowance is capped at `0.001 * max(1, largest absolute reward)` over relevant steps. With `truncation="zero"`, the target at the limit is zero, only the absolute tolerance applies, and that reward cannot raise the cap elsewhere.
- [Group baselines](frameworks.md#advantages-from-a-group-baseline) include every scored row in the statistics. Only visible tokens provide evidence about advantages. At least one group must show a resolvable difference between visible samples to pass. With leave-one-out scaling, each sample uses the spread of the other scores and keeps the raw difference when they are identical.

## Stopping and interpretation

Both trainer adapters interrupt execution, guard optimizer steps and compare parameter digests. A broken observer can allow gradient computation before the guard fires. Run trusted code in a dedicated process. Callbacks and graders still execute and can have external effects.

The [report](../src/rewardcheck/report.py) gives priority to **ERROR**, then **FAIL**, then **UNKNOWN**. Only a nonempty report with all checks passing sets `report.ok` to true. A pass covers the observed signal up to the stated boundary. Gradients and eventual policy quality remain untested.

[Read a finding](frameworks.md#reading-the-result) · [Runnable examples](../examples) · [CPU timings](benchmarks/README.md)
