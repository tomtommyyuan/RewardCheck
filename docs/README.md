# Test a trainer before the first update

[Array quickstart](../README.md#quickstart) · [Framework mappings](frameworks.md) · [How it works](how-it-works.md) · [Validation](validation/README.md) · [CPU timings](benchmarks/README.md)

Start with the trainer you use. Each example introduces a bug, checks where it appears and verifies the fix on two inputs. **A passing pytest run prints a deliberate FAIL.** Remove `-s` to hide the reports.

Run the commands from the repository root with [uv](https://docs.astral.sh/uv/). Installing dependencies needs network access. Both examples run offline on CPU after installation. For the exact versions used in CI, follow the [locked setup](../CONTRIBUTING.md#run-a-trainer-in-isolation).

## Stable-Baselines3

[Pendulum example](../examples/test_pendulum.py) · [SB3 adapter](../src/rewardcheck/sb3.py)

```bash
uv venv --python 3.11 .venv-sb3
uv pip install --python .venv-sb3/bin/python --torch-backend cpu '.[sb3]' pytest
.venv-sb3/bin/python -m pytest -q -s examples/test_pendulum.py
```

PPO collects eight steps. The callback adds a bonus to step 6 in `_on_rollout_end`. The rollout buffer now contains the extra reward, but SB3 has already computed the advantages. Look for this finding in the output.

```text
FAIL gae_local env=0 t=6 expected=-9.65134 observed=-10.6513 delta=-1
```

Move the bonus to `_on_step` so it reaches the buffer before GAE. The example verifies the fix with seeds 23 and 41.

### Test your callback

Run this test from the repository root, then replace the imports from the example with your own factory and callback.

```python
from examples.test_pendulum import Bonus, make_model
from rewardcheck.sb3 import check_gae


def test_bonus_order():
    report = check_gae(make_model, callbacks=[Bonus()])
    assert report.ok, report
```

Pass a factory that creates a disposable model and environment on every call. It can load a trained checkpoint. Create fresh callbacks too. RewardCheck observes raw advantages after your callbacks finish one rollout, then closes the environment. The early stop can skip training-end hooks.

The adapter covers on-policy algorithms using the standard rollout buffer, including PPO, A2C, RecurrentPPO, TRPO and MaskablePPO. Buffers that override the advantage calculation and off-policy algorithms return `UNKNOWN`.

## TRL

[GRPO example](../examples/test_grpo.py) · [TRL adapter](../src/rewardcheck/trl.py)

```bash
uv venv --python 3.11 .venv-trl
uv pip install --python .venv-trl/bin/python --torch-backend cpu '.[trl]' pytest
.venv-trl/bin/python -m pytest -q -s examples/test_grpo.py
```

A format metric scores an answer the grader skipped. Look for `monitor.eligibility` at `group=0 answer=3` and `monitor.advantage` at all four answers. The corrected metric abstains wherever the grader does.

### Test a preference

If a grader rewards the wrong answer, its scores and advantages can still agree. Declare one pair whose ordering you know. Here answer 0 must score strictly higher than answer 2.

```python
from rewardcheck.trl import check_grpo


def grade(completions, **kwargs):
    return [float(text.strip() == "4") for text in completions]


def test_correct_answer_wins():
    prompt = "2 + 2 = ?"
    report = check_grpo(
        {prompt: ["4", "5", "3", "0"]},
        reward=grade,
        scale_rewards="group",
        prefer=(prompt, 0, 2),
    )
    assert report.ok, report
```

Change `==` to `!=` to see the preference fail. RewardCheck feeds your fixed answers through a tiny CPU trainer with a local byte tokenizer. It checks what reaches the first `compute_loss` call. This exercises your grader under controlled conditions. It leaves generation and the configuration of your production trainer untested.

### Bring your own scorer

- Use distinct prompts. Give each one a list of the same length with at least two distinct answers and no duplicates. Pass a dictionary for text prompts or a sequence of `(messages, answers)` pairs for chat. Use nonempty prompts, keep each field within 8,192 UTF-8 bytes and avoid the reserved tokens `<pad>` and `<eos>`.
- Accept `prompts`, `completions` and extra keyword arguments. Return one finite number or `None` per completion, in order. Use `async def` for an asynchronous scorer.
- Pass multiple functions as `reward=[quality, style]` with `reward_weights=[1.0, 0.2]`. Supply extra data as `columns={"answer": ["4"]}` with one entry per prompt.
- Choose `scale_rewards="none"`, `"group"` or `"batch"`. The adapter uses GRPO with `sum_then_normalize` and `beta=0`.
- Set `monitor_only=format_metric` to check a logging metric. The grader runs twice. It must give the same scores for the same texts for RewardCheck to isolate the metric's effect.

## Read a report

Use `assert report.ok, report` in pytest. All coordinates start at zero. A printed report shows up to 20 findings. Iterate over `report.findings` for the complete set. Inspect `report.boundary` for the observation point and trainer version. Check `report.note` for [estimator hints](frameworks.md#reading-the-result).

| Status | What to do |
|---|---|
| **PASS** | Every selected check passed. Try another seed or batch. |
| **FAIL** | Inspect the first inconsistent position, compare expected and observed values, and keep the repaired case as a regression test. |
| **UNKNOWN** | Check for missing values, ambiguous rows, insufficient precision or an unsupported estimator. |
| **ERROR** | Review arguments, callbacks and stop guards. Set `REWARDCHECK_DEBUG=1` locally to surface the original exception. |

Use trusted code in an isolated test process. Callbacks and graders can write logs, contact services or change external state. The adapters temporarily change process-wide framework settings. Avoid concurrent calls, shared environments, live trainers and hardware control. See [safe use and reporting](../SECURITY.md).

## Tested configurations

| Path | Python | Coverage |
|---|---|---|
| Arrays | 3.10–3.14 | Lists, NumPy, JAX and Torch. Device tensors are compared on the host. |
| SB3 | 3.10–3.14 | [12 releases](../src/rewardcheck/sb3.py) from 2.0.0 to 2.9.2. CPU, MPS and [CUDA](../tests/compat/test_cuda.py) rollouts. |
| TRL | 3.10, 3.11, 3.13 | [17 release pairs](../src/rewardcheck/_runner.py) spanning TRL 1.6.0–1.20.0 and Transformers 4.56.2–5.27.1. CPU only. |

The [validation record](validation/README.md) lists the platforms and combinations exercised. Other releases can run with a `release outside the tested set` note. TRL 1.5.1 counts a row with no scores as zero. If your scorer abstains, the report can flag this difference.

To watch both examples without installing the trainers, use `asciinema play docs/demo.cast` with the [recorded session](demo.cast).
