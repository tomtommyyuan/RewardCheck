<p align="center">
  <img src="docs/assets/rewardcheck.png" width="144" height="144" alt="A swift in the shape of a check mark">
</p>

<h1 align="center">RewardCheck</h1>

<p align="center"><strong>The Final Exam for RL Training.</strong></p>

<p align="center">
  <a href="https://github.com/tomtommyyuan/RewardCheck/actions/workflows/checks.yml"><img src="https://github.com/tomtommyyuan/RewardCheck/actions/workflows/checks.yml/badge.svg?branch=main" alt="Checks"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.10%2B-5865F2" alt="Python 3.10+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-09876C" alt="Apache-2.0"></a>
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="docs/README.md">Trainer examples</a> ·
  <a href="docs/frameworks.md">Frameworks</a> ·
  <a href="docs/how-it-works.md">How it works</a> ·
  <a href="docs/validation/README.md">Validation</a> ·
  <a href="CONTRIBUTING.md">Contributing</a>
</p>

**RewardCheck tests how reinforcement learning trainers turn rewards into advantages.** Run it before the first optimizer step or as a regression test in CI.

A callback can add a bonus too late. A logging metric with weight zero can change the group average. Both runs can look fine on a reward curve. RewardCheck points to the step or sample where the numbers disagree.

Bring a short rollout, a group of scored samples, or a scoring function and fixed answers. No GPU, model download or LLM call is required.

## Quickstart

Install from source with Python 3.10 or newer in a virtual environment. The array checks have **no runtime dependencies**.

```bash
git clone https://github.com/tomtommyyuan/RewardCheck.git
cd RewardCheck
python -m pip install .
```

Suppose a three-step episode pays `[1, 2, 3]`. With zero value estimates and `gamma = gae_lambda = 1`, the advantages are the remaining rewards summed at each step, `[6, 5, 3]`. Now a callback adds a bonus to the middle reward.

```python
from rewardcheck.gae import check_arrays

report = check_arrays(
    rewards=[1, 3, 3],     # The bonus is in the log.
    advantages=[6, 5, 3],  # The trainer computed these before the bonus.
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

At step 1 the stored reward is 3 and the next advantage is 3. The trainer recorded 5. RewardCheck checks each step against its immediate neighbors, so the failure points straight to the middle step.

Apply the bonus **before** computing advantages. Change `advantages` to `[7, 6, 3]` and run again. Keep `assert report.ok, report` in your test to catch a regression.

## Choose a check

| What you have | Use | What it checks |
|---|---|---|
| A rollout with value estimates | [`gae.check_arrays`](docs/frameworks.md#advantages-from-a-value-function) | Generalized advantage estimation (GAE) or returns across episode boundaries, time limits and padding |
| Scores and advantages for grouped samples | [`grpo.check_arrays`](docs/frameworks.md#advantages-from-a-group-baseline) | Advantages under your grouping, normalization and leave-one-out rules |
| A Stable-Baselines3 model factory | [`sb3.check_gae`](docs/README.md#stable-baselines3) | Raw advantages after your callbacks finish one rollout |
| A TRL reward function | [`trl.check_grpo`](docs/README.md#trl) | Scores and answer identities against the advantages reaching a local GRPO trainer's loss function |

The [framework guide](docs/frameworks.md) maps training buffers to arguments for CleanRL, PureJaxRL, MAPPO, Tianshou, verl, OpenRLHF, NeMo RL and more. You can use the array checks with your own training loop too.

## When a zero-weight metric changes training

In the [GRPO example](examples/test_grpo.py), the grader skips the last answer. Adding a format metric gives that answer a score of zero. Even at weight zero, the metric makes the answer count toward the group statistics in the tested TRL releases.

| Answer | Grader | Advantage before | With metric |
|---|---:|---:|---:|
| `"4"` | 1 | +0.577 | +0.866 |
| `" 04\n"` | 1 | +0.577 | +0.866 |
| `"3"` | 0 | −1.155 | −0.866 |
| `"unsure"` | `None` | 0 | **−0.866** |

All four advantages changed. Make the metric return `None` wherever the grader abstains, then [rerun the test](docs/README.md#trl). RewardCheck checks eligibility and the measured change in advantages separately.

## What a pass means

Only **PASS** makes `report.ok` true. **FAIL** identifies a contradiction. **UNKNOWN** means the evidence or precision is insufficient. **ERROR** means the check could not run safely or the inputs were invalid. [Read a report](docs/README.md#read-a-report) for next steps.

A pass covers the batch and calculation you checked. A mathematically consistent grader can still prefer the wrong answer. You can [declare a preference](docs/README.md#test-a-preference). Gradients, convergence and policy quality remain outside the check.

- [How it works](docs/how-it-works.md) explains the equations and where each adapter stops.
- [Validation](docs/validation/README.md) covers 57 CPU configurations, V100 checks and 12 internal blind cases.
- [CPU timings](docs/benchmarks/README.md) include all 40 samples and the installation costs.

## Contributing

Start with [one regression test](CONTRIBUTING.md#run-your-first-test) or [request support for a framework](https://github.com/tomtommyyuan/RewardCheck/issues/new/choose). See the [changelog](CHANGELOG.md) for recent changes.

## License

RewardCheck is licensed under the [Apache License 2.0](LICENSE).
