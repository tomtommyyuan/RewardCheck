# Contributing to RewardCheck

Start with a small falsifiable case. Say what information exists at the observation point, what must remain invariant, and what would make the result unknowable. Keep the trainer-specific logic near the two entry points. The result types and numerical checks use the standard library.

## Reproduce the checks

Use Python 3.11 and uv from the repository root. Each trainer gets a separate environment. The base lane imports no training framework.

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python --group dev
uv pip install --python .venv/bin/python --no-deps -e .
.venv/bin/python scripts/verify.py base
```

For a trainer lane, choose `lane=sb3` or `lane=trl` in the following shell block. macOS commands target Apple Silicon. Linux locks are for CPU wheels on arm64 and x86-64.

```bash
lane=sb3
case "$(uname -s)-$lane" in
  Darwin-sb3) lock=requirements/sb3-macos-arm64.txt ;;
  Darwin-trl) lock=experiments/requirements-macos-arm64.txt ;;
  Linux-*) lock=requirements/$lane-linux.txt ;;
esac
python_path=".venv-$lane/bin/python"
uv venv --python 3.11 ".venv-$lane"
uv pip install --python "$python_path" --torch-backend cpu --only-binary :all: --require-hashes -r "$lock"
uv pip install --python "$python_path" --no-deps -e .
"$python_path" scripts/verify.py "$lane"
```

The wrapper runs the selected tests, rejects skips and runs the matching public example. Base also checks Ruff formatting and linting, strict mypy, and the 2,200-line ceiling for all Python in the package. The [workflow](.github/workflows/checks.yml) isolates the three jobs and disables networking for their test commands. To run a subset directly use `python -m pytest -q -m sb3` or `python -m pytest -q -m trl` with that lane's interpreter. The default pytest selection excludes both trainers and the upstream lanes.

```bash
uv build
.venv/bin/python scripts/check_dist.py
```

Distribution checks use temporary environments and may need network access to install build tools. [Blind replay](docs/validation/README.md) and [timings](docs/benchmarks/README.md) are separate from routine CI.

## Check against upstream code

[scripts/compat.py](scripts/compat.py) builds one environment per lane in `.compat/` and runs the matching tests against released trainers and pinned source checkouts. The first run of a lane needs uv, git and network access. A lane fails on any skipped test. On Linux arm64 the rl_games and Sample Factory lanes build native extensions and import OpenCV, so they also need gcc, g++ and libGL.

```bash
.venv/bin/python scripts/compat.py               # list the lanes
.venv/bin/python scripts/compat.py sb3 trl       # every tested SB3 and TRL release
.venv/bin/python scripts/compat.py skrl agents   # single lanes
.venv/bin/python scripts/compat.py purejaxrl mappo nemo_rl
.venv/bin/python scripts/compat.py all
```

### CUDA checks

The hardware tests run separately from the CPU matrix. On a CUDA node with a matching driver, use a fresh environment. This combination was tested on a V100.

```bash
uv venv --python 3.11 .venv-cuda
py=.venv-cuda/bin/python
uv pip install --python "$py" --torch-backend cu126 torch==2.8.0 stable-baselines3==2.7.0 \
  sb3-contrib==2.7.0 gymnasium==1.2.0 numpy==2.4.6 pytest==9.2.0
uv pip install --python "$py" --no-deps -e .
"$py" -m pytest -q -m compat tests/compat/test_cuda.py
```

The [CUDA tests](tests/compat/test_cuda.py) require on-device policy values and exercise GAE and GRPO with CUDA tensors. The TRL trainer itself stays on CPU.

### Adding a trainer

A release enters `TESTED` in [sb3.py](src/rewardcheck/sb3.py) or [_runner.py](src/rewardcheck/_runner.py) after its lane passes. A new trainer gets a file in [tests/compat](tests/compat) and a lane with pinned versions. The file runs the trainer's own code, expects a pass on a healthy rollout and expects the exact coordinate of a planted fault. Add its row to the [framework page](docs/frameworks.md).

## A useful change includes

- A minimal healthy input, an intervention before the observer, a repair and a case with insufficient evidence.
- An expectation computed independently of the trainer. Verify precise coordinates and check that legal row permutations still pass.
- A stop-guard test if the observation point changes. Check cleanup, parameter digests and privacy on success and failure.
- The pinned versions and CPU results. Recheck upstream source digests before updating locks. Keep test data synthetic and leave raw user text, absolute paths and credentials out of reports.

Read [how the checks work](docs/how-it-works.md) before changing a numerical rule or observation point.
