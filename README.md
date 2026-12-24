<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/wordmark-dark.png">
    <img src="docs/assets/wordmark.png" width="520" alt="RewardCheck" title="The Final Exam for RL Training.">
  </picture>
</p>

<p align="center">
  <a href="#quickstart"><img src="https://img.shields.io/badge/Quickstart-4f55df?style=for-the-badge&logo=python&logoColor=white" alt="Quickstart"></a>
  <a href="docs/frameworks.md"><img src="https://img.shields.io/badge/Frameworks-087e70?style=for-the-badge&logo=readthedocs&logoColor=white" alt="Frameworks"></a>
  <a href="docs/README.md"><img src="https://img.shields.io/badge/Examples-36415d?style=for-the-badge&logo=github&logoColor=white" alt="Trainer examples"></a>
  <a href="docs/validation/README.md"><img src="https://img.shields.io/badge/Validation-2760bb?style=for-the-badge&logo=githubactions&logoColor=white" alt="Validation"></a>
</p>

# A General-Purpose RL Training Checker

**RewardCheck** finds silent bugs in reinforcement learning before the first optimizer step. Give it a batch from a robot simulator, a multi-agent game, or an LLM trainer. It pinpoints the step or sample where the trainer's returns or advantages disagree with the recorded rewards.

- **Environment-agnostic.** Check a saved rollout without replaying the environment.
- **Framework-agnostic.** Pass Python lists, NumPy arrays, JAX arrays, or PyTorch tensors.
- **Algorithm-agnostic.** Checks follow the estimator. PPO, A2C, and MAPPO can share one GAE test.

## Quickstart

The array checks run on **Python 3.10+** with **zero runtime dependencies**. No GPU or LLM calls required.

```bash
python -m pip install git+https://github.com/tomtommyyuan/RewardCheck.git
```

A callback adds a bonus **after** the trainer computes advantages. Can you spot the stale value?

```python
from rewardcheck.gae import check_arrays

report = check_arrays(
    rewards=[1, 3, 3],     # The middle reward went from 2 to 3.
    advantages=[6, 5, 3],  # Still based on [1, 2, 3].
    values=[0, 0, 0],
    dones=[False, False, True],
    gamma=1.0,
    gae_lambda=1.0,
)
print(report.findings[0])
```

```text
FAIL gae_local env=0 t=1 expected=6 observed=5 delta=-1 check reward timing and episode boundaries
```

At step 1, the reward and the next advantage sum to **6**. The trainer stored **5**. Apply the bonus before computing advantages, rerun with `[7, 6, 3]`, and keep `assert report.ok, report` in CI.

<details>
<summary><strong>GRPO example · A zero-weight metric changes every advantage</strong></summary>

In the [TRL example](examples/test_grpo.py), the grader skips the last answer. A format metric gives it a score of zero. In the tested TRL releases, that score makes the answer count toward the group statistics, even though the metric has zero weight.

| Answer | Grader | Original advantage | With metric |
|---|---:|---:|---:|
| `"4"` | 1 | +0.577 | +0.866 |
| `" 04\n"` | 1 | +0.577 | +0.866 |
| `"3"` | 0 | −1.155 | −0.866 |
| `"unsure"` | `None` | 0 | **−0.866** |

Return `None` from the metric wherever the grader abstains. [Run the example](docs/README.md#trl) to see RewardCheck verify both sample eligibility and the resulting advantages.

</details>

## Use your own trainer

The [framework guide](docs/frameworks.md) maps training buffers to arguments for CleanRL, PureJaxRL, MAPPO, Tianshou, verl, OpenRLHF, NeMo RL, and more.

| Start with | Entry point | What it checks |
|---|---|---|
| A rollout with value estimates | [`gae.check_arrays`](docs/frameworks.md#advantages-from-a-value-function) | GAE and returns across episode boundaries, time limits, and padding |
| Grouped samples | [`grpo.check_arrays`](docs/frameworks.md#advantages-from-a-group-baseline) | GRPO and RLOO baselines, scaling, and token masks |
| A Stable-Baselines3 model factory | [`sb3.check_gae`](docs/README.md#stable-baselines3) | Raw advantages after your rollout callbacks run |
| A TRL reward function | [`trl.check_grpo`](docs/README.md#trl) | Scores for fixed answers against the advantages entering the GRPO loss |

### What a pass means

Only **PASS** makes `report.ok` true. [Read a report](docs/README.md#read-a-report) to distinguish a failed check from missing evidence or an execution error.

A pass covers the batch and estimator you checked. Current checks cover generalized advantage estimation (GAE), λ-returns, and group baselines. [V-trace and off-policy targets](docs/frameworks.md#not-covered), gradients, and policy quality are outside that scope.

[How it works](docs/how-it-works.md) · [57 CPU configurations and CUDA checks](docs/validation/README.md) · [CPU timings](docs/benchmarks/README.md) · [CI](https://github.com/tomtommyyuan/RewardCheck/actions/workflows/checks.yml)

## Contributing

Have a training bug that RewardCheck should catch? [Share a minimal example](https://github.com/tomtommyyuan/RewardCheck/issues/new/choose) with synthetic data, or [add a regression test](CONTRIBUTING.md#write-a-regression-test).

[Contributing guide](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) · [Apache License 2.0](LICENSE)
