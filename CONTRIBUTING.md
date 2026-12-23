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

For a trainer lane, choose `lane=sb3` or `lane=trl` in the following shell block. macOS commands target Apple Silicon. Linux locks are for CPU wheels. Linux execution has been checked on arm64.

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

The wrapper runs the selected tests, rejects skips and runs the matching public example. Base also checks Ruff formatting and linting, strict mypy, and the 2,200-line ceiling for all Python in the package. The [workflow](.github/workflows/checks.yml) isolates the three jobs and disables networking for their test commands. To run a subset directly use `python -m pytest -q -m sb3` or `python -m pytest -q -m trl` with that lane's interpreter. The default pytest selection excludes both trainers.

```bash
uv build
.venv/bin/python scripts/check_dist.py
```

Distribution checks use temporary environments and may need network access to install build tools. [Blind replay](docs/validation/README.md) and [timings](docs/benchmarks/README.md) are separate from routine CI.

## A useful change includes

- A minimal healthy input, an intervention before the observer, a repair and a case with insufficient evidence.
- An expectation computed independently of the trainer. Verify precise coordinates and check that legal row permutations still pass.
- A stop-guard test if the observation point changes. Check cleanup, parameter digests and privacy on success and failure.
- The pinned versions and CPU results. Recheck upstream source digests before updating locks. Keep test data synthetic and leave raw user text, absolute paths and credentials out of reports.

Read [how the checks work](docs/how-it-works.md) before changing a numerical rule or observation point.
