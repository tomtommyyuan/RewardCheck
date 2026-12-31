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

**RewardCheck** finds silent bugs in reinforcement learning before the first optimizer step. Give it a batch from a robot simulator, a multi-agent game, or an LLM trainer. It pinpoints where a reward went missing, a stored observation slipped by one step, or a trainer computed inconsistent returns or advantages. If a separate inference engine writes the rollouts, it also finds the token where [engine and trainer disagree about the policy](#engine-and-trainer-parity).

- **Environment-agnostic.** Check a saved rollout without replaying the environment.
- **Framework-agnostic.** Pass Python lists, NumPy arrays, JAX arrays, or PyTorch tensors.
- **Algorithm-agnostic.** Checks follow the estimator. PPO, A2C, and MAPPO can share one GAE test.

## Check the training run you already launch

Wrap your existing **Stable-Baselines3** PPO or A2C callbacks once. Keep the same training command.

```python
from rewardcheck.sb3 import FirstRollout

model.learn(total_timesteps=1_000_000, callback=FirstRollout(callbacks))
```

Use `FirstRollout()` if you have no callbacks. RewardCheck reads the first complete rollout
after your callbacks run, checks raw advantages and returns, then leaves later rollouts alone.
By default it reports problems and training continues. Use `strict=True` to stop before
the first update unless the check passes. Use [required coverage](docs/integration.md#require-evidence-for-a-particular-check)
to make specific evidence mandatory.

| Your project | One-time setup |
|---|---|
| SB3 PPO or A2C | [Wrap the callbacks](docs/integration.md#stable-baselines3) |
| RSL-RL 6.1.0 PPO | [Change one config field](docs/integration.md#rsl-rl) |
| CleanRL PPO | [Insert a first-batch check](examples/integration/cleanrl_ppo.py.txt) |
| TRL scorer, SB3 callback or custom simulator | [Copy one pytest test into your project](examples/integration/README.md) |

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

At step 1, the reward and the next advantage sum to **6**. The trainer stored **5**. Apply the bonus before computing advantages, rerun with `[7, 6, 3]`, and keep `report.assert_ok()` in CI.

### What if the reward was already wrong before GAE?

A simulator computes a success bonus and drops it from the step reward. The trainer computes perfectly consistent advantages. Check the two records independently.

```python
from rewardcheck import terms

report = terms.check_arrays(
    terms={"alive": [1, 1], "success": [0, 1]},
    rewards=[1, 1],  # what the simulator actually returned
)
print(report.findings[0])  # FAIL reward_sum env=0 t=1 expected=2 observed=1
```

In the [100-environment CPU example](examples/robotics/missing_bonus.py), a bonus worth **0.1%** of the absolute reward mass changes **10%** of the raw advantages. [Run the example and check a robot rollout](docs/robotics.md).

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

## Engine and trainer parity

An LLM trainer assumes that its tokens were sampled from the policy it is about to update. A weight update that never arrived, scores shifted by one token or a forgotten top-p breaks that, and no error is raised. `rewardcheck parity` compares the engine's log probability of every sampled token with the trainer's.

**Can two scores agree and still describe the wrong sampling policy?** After installation, replay a [Qwen3 response](docs/validation/parity.md#offline-gpu-replay) on CPU. No model download or login is needed.

```bash
rewardcheck parity demo
```

```text
Raw scores only   PASS
  scores=PASS sampling=UNKNOWN correction=NOT_CHECKED

Add sampling scores   FAIL
  scores=PASS sampling=FAIL correction=NOT_CHECKED
```

At token 4 the engine and frozen trainer give nearly identical probabilities, 0.04142% and 0.04140%. At the actual sampling temperature of 0.7 the probability is **0.00440%**. The demo intentionally replays a log that claims temperature 1. A raw score check alone cannot catch that mistake.

<details>
<summary>Check a saved case where the sampling scores are missing</summary>

In this [sample](examples/parity), the engine used top-p 0.95 and nobody recorded it. The gaps between the two scores are as small as in a healthy run.

```bash
git clone https://github.com/tomtommyyuan/RewardCheck.git && cd RewardCheck
rewardcheck parity check examples/parity/top-p --baseline examples/parity/limits.json
```

```text
UNKNOWN [arrays, A engine vs C trainer, responses=8, tokens=768, weights=7, limits p99 0.161164 and 0.26% beyond x2 (4 healthy runs, 9216 tokens)]
  UNKNOWN parity_mean expected=1 observed=0.971635 delta=-0.0283654 a low ratio can reflect top-p, top-k, other filters, rounding or selection
  coverage: scores=UNKNOWN sampling=UNKNOWN correction=NOT_CHECKED
  next: recapture_raw_scores_at_temperature_1
```

The shift suggests filtering, but sample selection could also produce it. To check the sampling claim directly, [record raw and processed scores](docs/parity.md#another-trainer). The report ends with **the next measurement to take**. It returns UNKNOWN when the evidence cannot support a verdict, for example when nobody recorded which weights each side held. [Capture a batch from verl, slime or your own trainer](docs/parity.md#capture-a-batch).

</details>

[Check your own batch](docs/parity.md#capture-a-batch) · [Choose limits](docs/parity.md#set-the-limits) · [Check loss correction](docs/parity.md#check-the-correction-that-reaches-the-loss)

The check was tested on upstream code from before and after [70 real fixes](docs/validation/parity-bugs.md) in verl, vLLM, SGLang, TRL and six other projects. With equal weights declared and the minimum reduced to one prompt and four tokens for these short fixtures, all 71 sound captures pass and 61 of 62 faulty ones fail. The last one stays undecided. [Read how it was tested](docs/validation/parity.md), including the blind runs, a live vLLM engine and what it misses.

## Use your own trainer

The [framework guide](docs/frameworks.md) maps training buffers to arguments for CleanRL, PureJaxRL, MAPPO, Tianshou, verl, OpenRLHF, NeMo RL, and more.

| Start with | Entry point | What it checks |
|---|---|---|
| Per-step reward contributions | [`terms.describe`, `terms.check_arrays`](docs/robotics.md#read-the-table) | Magnitudes, activation rates, payment events and the recorded total |
| A fixed rollout and critic | [`sensitivity.check_arrays`](docs/robotics.md#remove-a-term-on-the-recorded-rollout) | How each additive term affects raw GAE |
| Parallel or recurrent rollouts | [`rollout`](docs/robotics.md#match-observations-to-actions) | Actor and buffer observations, trajectory padding, sample IDs, weights and loss divisors |
| Accepted actions or tokens | [`support.check_arrays`](docs/action-support-and-optimizer.md#check-the-mask-used-to-sample-an-action) | Action legality, applied masks and forbidden probability mass |
| A model and its optimizers | [`optimizer.check_parameters`](docs/action-support-and-optimizer.md#check-which-optimizer-owns-each-parameter) | Parameter ownership, duplicate registrations and optional update evidence |
| Chat messages and the IDs of their tokens | [`supervision.check_tokens`](docs/token-supervision.md) | Which tokens a loss learns after truncation, packing and masking, and the input position that predicts each label |
| A rollout with value estimates | [`gae.check_arrays`](docs/frameworks.md#advantages-from-a-value-function) | GAE and returns across episode boundaries, time limits, and padding |
| Grouped samples | [`grpo.check_arrays`](docs/frameworks.md#advantages-from-a-group-baseline) | GRPO and RLOO baselines, scaling, and token masks |
| A Stable-Baselines3 model factory | [`sb3.check_rollout`](docs/integration.md#stable-baselines3) | Raw advantages, returns and finite policy inputs for standard PPO or A2C |
| A TRL reward function | [`trl.check_grpo`](docs/README.md#trl) | Scores for fixed answers against the advantages entering the GRPO loss |
| Tokens from an inference engine | [`parity.check`](docs/parity.md) | The engine's log probabilities against the trainer's, token by token |

### What a pass means

Only **PASS** makes `report.ok` true. [Read a report](docs/README.md#read-a-report) to distinguish a failed check from missing evidence or an execution error.

A pass covers the supplied evidence for one batch. A correct sum can still use the wrong reward weights, and a correct padding mask says nothing about which rows a loss consumed. [V-trace and off-policy targets](docs/frameworks.md#not-covered), gradients, and policy quality are outside that scope.

[How it works](docs/how-it-works.md) · [57 CPU configurations and CUDA checks](docs/validation/README.md) · [93 log probability bugs](docs/validation/parity-bugs.md) · [CPU timings](docs/benchmarks/README.md) · [CI](https://github.com/tomtommyyuan/RewardCheck/actions/workflows/checks.yml)

## Contributing

Have a training bug that RewardCheck should catch? [Share a minimal example](https://github.com/tomtommyyuan/RewardCheck/issues/new/choose) with synthetic data, or [add a regression test](CONTRIBUTING.md#write-a-regression-test).

[Contributing guide](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) · [Apache License 2.0](LICENSE)
