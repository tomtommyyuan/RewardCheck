# Installed CPU timings · 2026-12-22

[All 40 samples, cold installs and hashes](cpu.json) · [Timing script](../../scripts/benchmark.py) · [SB3 lock](../../requirements/sb3-linux.txt) · [TRL lock](../../requirements/trl-linux.txt)

| Single-file pytest | Fresh processes | p50 | p95 | First / slowest | Cold dependencies | Received |
|---|---:|---:|---:|---:|---:|---:|
| Pendulum · PPO | 20 | 2.127 s | 2.189 s | 2.272 / 2.272 s | 24.98 s | 252,043,609 bytes |
| Fixed answers · GRPO | 20 | 3.511 s | 3.641 s | 3.571 / 3.689 s | 27.74 s | 324,810,679 bytes |

One Docker Linux arm64 container on an Apple M3 Max, three-CPU quota, CPython 3.11.18, CPU torch 2.16.0, pytest 9.2.0. OMP, MKL and OpenBLAS thread counts set to one. The machine also ran other development work. No GPU, generation, remote inference or external network during tests.

For each stack we created a fresh virtual environment, then timed uv 0.11.8 installing the hashed Linux lock with `--no-cache --torch-backend cpu --only-binary :all: --require-hashes`. Received bytes are differences in the container's eth0 counter including network overhead. These times exclude Python, uv, environment creation and the local wheel. The container was then disconnected from the network. We installed the local wheel with `--offline --no-deps` and ran copies of the two examples outside the checkout.

Each sample includes starting Python, pytest, imports, creating and checking the failing case and both repairs, and process shutdown. Sequential runs, SB3 first, no discarded warmups. These measurements use a locally built wheel in the two isolated environments with dependencies already installed. File caches can persist. p50 is the median and p95 is the 19th sorted sample. Neither is a comparison with writing a test by hand. Run from a directory containing the examples with both environments ready.

```bash
python3 scripts/benchmark.py .venv-sb3/bin/python .venv-trl/bin/python
```
