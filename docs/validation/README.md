# Validation

[Run the tests](../../CONTRIBUTING.md) · [Framework coverage](../frameworks.md) · [CPU timings](../benchmarks/README.md) · [Raw results](expansion.json)

The checks below use known faults. A useful result identifies the affected sample or step and passes once the fault is repaired. Cases with too little evidence should return `UNKNOWN`.

## Platform and trainer checks

The December 23, 2026 [snapshot](expansion.json) records package file hashes, environment details and individual test counts. Counts across versions include repeated tests.

| Environment | What ran | Result |
|---|---|---|
| macOS arm64, offline Docker Linux arm64 and Linux x86-64 | Base, SB3, TRL and both examples | 148 + 53 + 85 tests and 2 examples passed on each platform |
| macOS arm64 | [57 CPU configurations](../../scripts/compat.py) | 2,629 test executions, zero skips |
| Linux x86-64 | PureJaxRL, MAPPO, verl, NeMo RL, OpenRLHF and agent estimators | All 6 configurations passed |
| Tesla V100, Torch 2.8.0+cu126 | [CUDA checks](../../tests/compat/test_cuda.py) for PPO, A2C, RecurrentPPO and tensor inputs | 4 tests passed |

The upstream checks exercise specific components. [PureJaxRL](../../tests/compat/test_purejaxrl.py) runs two JAX scans. [MAPPO](../../tests/compat/test_mappo.py) uses the shared buffer with and without ValueNorm. [NeMo RL](../../tests/compat/test_nemo_rl.py) covers the GRPO estimator and prompt statistics. See the [upstream instructions](../../CONTRIBUTING.md#check-against-upstream-code) to reproduce a configuration.

### What the hardware tests establish

Across 28 additional SB3 rollouts on the V100, RewardCheck located all nine late reward changes at the planted coordinates. The optimizer guard stopped a run where the observer deliberately missed its callback. The array checks read CUDA tensors and compare values on the host. TRL ran on CPU. Distributed execution remains untested.

In a separate precision stress test, 480 healthy NeMo RL batches produced 295 `PASS` and 185 `UNKNOWN` results on macOS. Large shared score offsets were deliberately overrepresented. These counts illustrate a numerical limit and cannot estimate how often a production job will see `UNKNOWN`.

## Internal blind run

On December 22, 2026, a reviewer froze twelve synthetic inputs and a separate answer key before seeing product results. Two isolated environments ran the GAE and GRPO cases using only the inputs. Both observation files were frozen before the reviewer opened the key.

| Expected | Reported | Cases | Locations and reasons |
|---|---|---:|---|
| Healthy | PASS | 4/4 | No false alarms |
| Violation | FAIL | 4/4 | All 5 positions matched exactly |
| Missing evidence | UNKNOWN | 4/4 | All reasons matched |

All four repairs passed. In the monitor case, removing the metric only rechecks the baseline. The [GRPO example](../../examples/test_grpo.py) also tests a corrected metric. The [case-level results](score.json) include the input hashes, findings and repairs.

### Replay the cases

The answer key is now part of the repository, so a replay is a regression test. Set up the [base](../../CONTRIBUTING.md#run-your-first-test) and [TRL](../../CONTRIBUTING.md#run-a-trainer-in-isolation) environments. From the repository root, run the following commands with a fresh output directory.

```bash
out=$(mktemp -d)
.venv/bin/python tests/blind/run.py gae "$out"
.venv-trl/bin/python tests/blind/run.py grpo "$out"
.venv/bin/python tests/blind/score.py "$out" .venv-trl/bin/python
```

The expected summary is `12/12 exact, including repairs`. For additional controls, [the GAE tests](../../tests/test_gae_evidence.py) check 5,760 positions in 96 archived snapshots. Run the [original TRL experiment](../../experiments/rc01.py) with `.venv-trl/bin/python -m experiments --seed 23 --json`.
