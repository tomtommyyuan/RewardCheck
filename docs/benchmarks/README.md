# CPU timings

[Raw samples and hashes](cpu.json) · [Benchmark script](../../scripts/benchmark.py) · [SB3 lock](../../requirements/sb3-linux.txt) · [TRL lock](../../requirements/trl-linux.txt)

How long does it take to run a regression test after installation? Each sample starts a new Python process, imports the dependencies, checks a deliberate failure and two repairs, and shuts down.

## Installed examples

| Example | Processes | Median | p95 | First run | Slowest |
|---|---:|---:|---:|---:|---:|
| Pendulum · PPO | 20 | 2.127 s | 2.189 s | 2.272 s | 2.272 s |
| Fixed answers · GRPO | 20 | 3.511 s | 3.641 s | 3.571 s | 3.689 s |

These timings describe the December 22, 2026 build. The [original examples](https://github.com/tomtommyyuan/RewardCheck/tree/a54f49d91557a812e7d5b519b8268d379e495141/examples) match the recorded hashes. The GRPO example has since switched to English sample text. The raw measurements still refer to the original inputs.

The machine was an Apple M3 Max running a Docker Linux arm64 container with a three-CPU quota. The environment used CPython 3.11.18, CPU Torch 2.16.0 and pytest 9.2.0. OpenMP, MKL and OpenBLAS each used one thread. Other development work continued on the host.

The container had no external network during testing. Both examples ran outside the checkout against a locally built wheel. Each stack had its own environment. We ran SB3 first and TRL second, with no discarded warmups. File caches could persist. The p95 value is the 19th sorted sample out of 20.

## Cold dependency installation

| Stack | Elapsed | Bytes received |
|---|---:|---:|
| SB3 | 24.98 s | 252,043,609 |
| TRL | 27.74 s | 324,810,679 |

We timed uv 0.11.8 installing each hashed Linux lock in a fresh environment with `--no-cache --torch-backend cpu --only-binary :all: --require-hashes`. Bytes received come from changes in the container's eth0 counter and include network overhead. These timings exclude Python, uv, environment creation and the local wheel. We installed the wheel offline with `--offline --no-deps`.

## Time your checkout

Prepare both [trainer environments](../../CONTRIBUTING.md#run-a-trainer-in-isolation) and run the script from the repository root. It measures the installed examples and prints JSON. Dependency installation is a separate measurement.

```bash
python3 scripts/benchmark.py .venv-sb3/bin/python .venv-trl/bin/python
```
