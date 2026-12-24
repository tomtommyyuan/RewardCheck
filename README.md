# RewardCheck

**The Final Exam for RL Training.**

Catch a stale advantage or a misrouted reward before the first optimizer step. Bring a short simulation, a few fixed answers with your own scoring function, or the arrays your training loop already stores. Run it as a pytest assertion on CPU.

[Quickstart](#try-it-locally) · [中文快速开始](docs/quickstart.zh-CN.md) · [Find your trainer](docs/frameworks.md) · [30-second terminal demo](docs/demo.cast) · [Supported configurations](#what-a-pass-covers) · [Evidence](#evidence)

## Two failures that reward logs can miss

### A bonus arrived one callback too late

In this controlled [Pendulum example](examples/test_pendulum.py), the reward buffer contains the bonus. GAE was already computed. The rollout looks plausible until you compare these two values at step 6.

```text
FAIL gae_local env=0 t=6 expected=-9.65134 observed=-10.6513 delta=-1
```

Move the bonus from `_on_rollout_end` to `_on_step`. The same check passes on two seeds. The check uses the local GAE equation, so you don't need a reference policy or a table of correct actions.

### A metric with weight zero changed all four advantages

The [GRPO example](examples/test_grpo.py) scores three answers and abstains on the last. The format metric returns zero on that last answer. In TRL 1.6.0 and newer, a finite score from **any** reward function makes the row eligible for the group statistics.

| Answer | Primary score | Original advantage | With metric |
|---|---:|---:|---:|
| 0 | 1 | +0.577 | +0.866 |
| 1 | 1 | +0.577 | +0.866 |
| 2 | 0 | −1.155 | −0.866 |
| 3 | None | 0 | **−0.866** |

If you want the metric to be observational, let it abstain on the same rows. RewardCheck separately reports the inferred eligibility change and the measured advantage changes. A [zero-mean case](tests/test_trl_contract.py) shows why both checks matter.

## Try it locally

Use Python 3.11 and [uv](https://docs.astral.sh/uv/). From the repository root, choose one stack. Installation downloads dependencies. Both examples run offline after installation, with no model downloads, credentials or LLM calls. Each pytest test asserts the expected failure, fixes it and checks another batch. A green pytest run includes the deliberate failure.

**Stable-Baselines3**

```bash
uv venv --python 3.11 .venv-sb3
uv pip install --python .venv-sb3/bin/python --torch-backend cpu '.[sb3]' pytest
.venv-sb3/bin/python -m pytest -q -s examples/test_pendulum.py
```

**TRL**

```bash
uv venv --python 3.11 .venv-trl
uv pip install --python .venv-trl/bin/python --torch-backend cpu '.[trl]' pytest
.venv-trl/bin/python -m pytest -q -s examples/test_grpo.py
```

Use the [hashed environments](CONTRIBUTING.md) for exact reproduction. To watch the recorded run locally, use `asciinema play docs/demo.cast`.

## Put the exam in your project

Copy one of the examples and replace the inputs. The first two snippets assume you already have a model factory or grader. The third takes arrays from any other training loop.

```python
from rewardcheck.sb3 import check_gae


def test_bonus_order():
    report = check_gae(make_model, callbacks=[make_bonus_callback()])
    assert report.ok, report
```

Use a fresh, disposable model and environment for every call. RewardCheck runs one full rollout of the factory's model, with your callbacks first and a read-only observer last. It closes the environment. The early stop can bypass training-end hooks. A model that has trained before or was loaded from disk works too.

```python
from rewardcheck.trl import check_grpo


def test_metric_is_observational():
    report = check_grpo(
        examples, reward=reward, scale_rewards="group", monitor_only=format_metric
    )
    assert report.ok, report
```

Supply a dictionary mapping each prompt to equally many distinct answers, at least two per prompt. A prompt is a string, or a list of chat messages when you pass `(prompt, answers)` pairs. Your scorer receives `prompts`, `completions` and extra keyword arguments. Declare it with `async def` if it awaits. Return one finite number or `None` per row in the original order. With `monitor_only`, the primary grader runs twice and must return the same scores for the same texts.

Pass several scorers as a list with `reward_weights`. Pass `columns={"answer": [...]}` when a scorer reads another dataset column. To check a known preference, pass `prefer=(prompt, 0, 2)` for a group with at least three answers. This asserts that answer 0 should score strictly higher than answer 2. Without that declaration, a consistent but backwards grader can pass. All coordinates are zero-based.

```python
from rewardcheck.gae import check_arrays


def test_my_own_loop():
    report = check_arrays(
        rewards=rewards, values=values, advantages=advantages,
        dones=dones, last_values=last_values, gamma=0.99, gae_lambda=0.95,
    )
    assert report.ok, report
```

Copy the arrays where your loop computes its advantages. Lists, NumPy and JAX arrays and Torch tensors all work. [Find your trainer](docs/frameworks.md) shows which done flags to pass for PureJaxRL, how to keep MAPPO agents separate and how to check the leave-one-out normalization in NVIDIA NeMo RL.

## What a pass covers

| Entry point | Tested configuration | Last observation |
|---|---|---|
| [check_gae](src/rewardcheck/sb3.py) | SB3 2.0.0 to 2.9.2. Any on-policy algorithm with the standard rollout buffer, including PPO, A2C, RecurrentPPO, TRPO and MaskablePPO. Any policy, vector environment and wrapper | Raw advantages at the end of one rollout, before minibatch normalization |
| [check_grpo](src/rewardcheck/trl.py) | TRL 1.6.0 to 1.20.0 with transformers 4.56.2 to 5.27.1, in [17 release pairs](src/rewardcheck/_runner.py). GRPO, sum_then_normalize, beta 0, scale `none`, `group` or `batch` | Actual `compute_loss` inputs in a disposable tiny trainer with fixed rollouts and a local byte tokenizer |
| [gae.check_arrays](src/rewardcheck/gae.py) | GAE and returns from [single-agent, multi-agent and token rollouts](docs/frameworks.md#advantages-from-a-value-function) | The arrays you pass |
| [grpo.check_arrays](src/rewardcheck/grpo.py) | Arrays from verl, OpenRLHF, NVIDIA NeMo RL, ART, the Tinker cookbook and AReaL | Visible samples and their group scores |

A release outside these ranges still runs. The report then says `release outside the tested set`. TRL 1.5.1 and older score a row without any score as zero, so a scorer that abstains fails there and the note names that reading. Custom rollout buffers, off-policy algorithms, unknown scaling modes and advantages stored in half precision give UNKNOWN. Set `REWARDCHECK_DEBUG=1` to see the traceback behind an ERROR.

Tested on macOS arm64, Linux arm64 and Linux x86-64. SB3 rollouts also ran on MPS and [CUDA](tests/compat/test_cuda.py). The array checks accept CUDA tensors and compare their values on the host. The TRL probe runs on CPU.

Python 3.10 to 3.14 for the package and the SB3 path, 3.10, 3.11 and 3.13 for the TRL path. TRL accepts text up to 8,192 UTF-8 bytes per field, with nonempty prompts and reserved tokens `<pad>` and `<eos>` excluded. The controlled run replaces generation. It cannot validate your production Trainer, gradients, policy quality, or the meaning of undeclared scores. DQN remains a [test-only counterexample](tests/test_dqn.py).

`report.ok` requires every selected check to pass. Inspect `report.findings` for locations and reasons. **FAIL** identifies a violated relation. **UNKNOWN** means evidence, precision or support is insufficient. **ERROR** means the input, execution or stop guard failed. Only PASS lets the assertion through.

Use trusted local code in a dedicated test process. Callbacks and graders still execute, and may log, make network requests or change external state. The checks touch process-global framework settings. Avoid concurrent calls, live training instances, shared environments, hardware control and untrusted callbacks.

## Evidence

- [Validation results](docs/validation/expansion.json) include 57 CPU configurations on macOS, six upstream configurations on Linux x86-64 and [CUDA checks](CONTRIBUTING.md#cuda-checks) on a V100.
- [Upstream lanes](scripts/compat.py) run the checks against real releases and source checkouts in isolated environments. They cover the SB3 and TRL versions above, 107 RL Zoo configurations and the trainers on the [framework page](docs/frameworks.md). Each trainer lane also plants a late reward or a swapped advantage and expects the exact coordinate.
- [Twelve internal blind cases](docs/validation/README.md) covered healthy inputs, injected faults and missing evidence. All four repairs passed.
- [Forty fresh Linux processes](docs/benchmarks/README.md) ran the installed examples of the 2026-12-22 build. Observed p95 was 2.19 s for SB3 and 3.64 s for TRL. Installation time is separate.
- [Original TRL control](experiments/rc01.py) runs with `.venv-trl/bin/python -m experiments --seed 23 --json`. [GAE controls](tests/test_gae_evidence.py) check 5,760 positions in 96 archived snapshots.

[How the checks work](docs/how-it-works.md) · [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md)
