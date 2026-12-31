# Contributing to RewardCheck

A useful bug report can be as small as a few rewards and one unexpected advantage.
Use synthetic data and remove private prompts, file paths and credentials from reports.
For sensitive issues, follow the [security reporting guide](SECURITY.md).

- **Report a bug.** Include a runnable example, the result you expected and what you saw.
- **Request a framework.** Check the [framework guide](docs/frameworks.md) first. Tell us which
  trainer computes the signal and where you can read it.
- **Improve the docs.** Try the affected example and open a pull request with the correction.

## Run your first test

From the repository root, use [uv](https://docs.astral.sh/uv/) and Python 3.11 to match
[CI](.github/workflows/checks.yml). The base environment needs no training framework or GPU.

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python --group dev
uv pip install --python .venv/bin/python --no-deps -e .
.venv/bin/python -m pytest -q tests/test_gae.py::test_reward_changed_after_gae_is_one_violation
```

This [test](tests/test_gae.py) changes one reward after a reference calculation produces
the advantages. The test passes when RewardCheck reports exactly one `FAIL` at `env=0 t=6`.

Use the same environment to run the full base checks.

```bash
.venv/bin/python scripts/verify.py base
```

This runs Ruff, strict mypy and the base tests. It counts all Python source lines, with a budget of 5,100 for the core package and CLI
(including the first-rollout adapters) and 4,150 for
`src/rewardcheck/parity`. Use only the standard library for numerical checks and report
types. Keep optional framework imports in the adapters.

## Write a regression test

Start with [how the checks work](docs/how-it-works.md). Identify where the trainer exposes
the data and what you can compute independently at that point.

1. Show that a healthy batch passes. Include legal row permutations where order can vary.
2. Introduce one fault before capture. Assert the exact positions affected, then repair the
   input and check that it passes again.
3. Show when the evidence is insufficient. For example, a fully masked group batch should
   return `UNKNOWN`.

For isolated preflights, check that the optimizer cannot step, model parameters stay
unchanged and cleanup runs on both success and failure. See the [SB3](tests/test_sb3_safety.py)
and [TRL](tests/test_trl_safety.py) tests. For live checks, compare a healthy job with
the same seed and no checker. Inject a failure and verify strict mode stops before
the first optimizer step. See [FirstRollout](tests/test_sb3_live.py) and
[CheckedPPO](tests/compat/test_rsl_rl.py).

## Run a trainer in isolation

Set `lane=sb3` for Stable-Baselines3 or `lane=trl` for TRL. Each trainer uses its own
environment and hashed dependencies. The locks target Linux on x86-64 or arm64 and
macOS on Apple Silicon.

```bash
lane=sb3
case "$(uname -s)-$lane" in
  Darwin-sb3) lock=requirements/sb3-macos-arm64.txt ;;
  Darwin-trl) lock=experiments/requirements-macos-arm64.txt ;;
  Linux-*) lock=requirements/$lane-linux.txt ;;
esac
py=".venv-$lane/bin/python"
uv venv --python 3.11 ".venv-$lane"
uv pip install --python "$py" --torch-backend cpu --only-binary :all: --require-hashes -r "$lock"
uv pip install --python "$py" --no-deps -e .
"$py" scripts/verify.py "$lane"
```

SB3 and TRL run the selected tests and the matching [example](examples). On Linux,
`lane=rsl` runs the RSL-RL 6.1.0 suite with its own lock. On macOS, use
`python scripts/compat.py rsl_rl`. All four CI jobs reject skipped tests.
For a shorter SB3 or TRL run, use `"$py" -m pytest -q -m "$lane"` in
the same shell. Plain `pytest` selects only the base tests.

## Check against upstream code

[The compatibility script](scripts/compat.py) creates a separate environment in `.compat/`
for each selection. It pins the trainer release or source commit and prints the resolved
dependency versions. The first run needs uv, Git and network access.

```bash
.venv/bin/python scripts/compat.py            # List available environments
.venv/bin/python scripts/compat.py skrl       # Run one framework
.venv/bin/python scripts/compat.py sb3 trl    # Run both release matrices
```

Use `all` to run the entire matrix. A skipped test fails its environment. On Linux arm64,
rl_games and Sample Factory also need gcc, g++ and libGL.

The parity adapters run against upstream code in `verl`, `verl_capture` and `slime`. The second
one applies [the capture patch](patches/verl-capture.patch) to the verl commit it was written for.
`backward` needs no trainer. It compares [reduction records](docs/gradient-accumulation.md) with
real PyTorch backward calls on accumulated microbatches and on two CPU Gloo processes.

To add a framework, pin its version in the script and exercise its own training code in
[tests/compat](tests/compat). See the [skrl example](tests/compat/test_skrl.py). Document the
array mapping in the [framework guide](docs/frameworks.md). For SB3 or TRL releases,
verify the matching tests before expanding `TESTED` in [sb3.py](src/rewardcheck/sb3.py)
or [_runner.py](src/rewardcheck/_runner.py). Recheck upstream source digests when updating locks.

### CUDA checks

On a CUDA host with a compatible driver, use a separate environment. The following
versions were tested on a V100.

```bash
uv venv --python 3.11 .venv-cuda
py=.venv-cuda/bin/python
uv pip install --python "$py" --torch-backend cu126 torch==2.8.0 stable-baselines3==2.7.0 \
  sb3-contrib==2.7.0 gymnasium==1.2.0 numpy==2.4.6 pytest==9.2.0
uv pip install --python "$py" --no-deps -e .
"$py" -m pytest -q -m compat tests/compat/test_cuda.py
```

The [CUDA tests](tests/compat/test_cuda.py) verify on-device policy values for PPO, A2C
and RecurrentPPO and exercise the GAE and GRPO array checks with CUDA tensors. They
also check masked sampling, frozen snapshots and Adam steps with and without an AMP
overflow. The TRL trainer runs on CPU.

## Repeat the parity experiments

These results are on the [validation page](docs/validation/parity.md). They need no GPU and run
separately from CI. The first three commands use the TRL environment from above. The last one uses
the environment that `scripts/compat.py verl` creates.

```bash
out=.compat/parity
.venv-trl/bin/python -m experiments.parity train "$out"             # About 10 minutes
.venv-trl/bin/python -m experiments.parity measure "$out" --jobs 4  # About 2 minutes
.venv-trl/bin/python -m experiments.parity_stress "$out/stress.json"
.compat/venv-verl/bin/python -m experiments.alerts "$out"
```

The live engine needs the CPU build of vLLM and glibc 2.39 or newer. All six parts take about 25
minutes and at most 6 GB of memory.

```bash
echo "torch==2.14.0" > .compat/override.txt
uv venv --python 3.11 .venv-vllm
uv pip install --python .venv-vllm/bin/python --override .compat/override.txt \
  "https://github.com/vllm-project/vllm/releases/download/v0.36.0/vllm-0.36.0%2Bcpu-cp311-abi3-manylinux_2_39_x86_64.whl"
uv pip install --python .venv-vllm/bin/python --no-deps -e .
.venv-vllm/bin/python -m experiments.parity_vllm "$out"
```

To run the code behind a real bug, follow the [reproduction guide](experiments/parity_bugs).

## Open a pull request

Describe the change, include the commands you ran and flag any untested configurations.
For packaging changes, start with an empty `dist/` and verify both distributions in clean
environments. Installing build tools may need network access.

```bash
uv build
.venv/bin/python scripts/check_dist.py
```

[Blind replay](docs/validation/README.md) and [CPU benchmarks](docs/benchmarks/README.md)
run separately from routine CI.
