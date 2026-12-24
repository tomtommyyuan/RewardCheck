# Validation

## Upstream and hardware checks · 2026-12-23

[Machine-readable results](expansion.json) include hashes of each package file. The input manifest identifies the original validation snapshot. The package file hashes can be checked directly against this checkout.

- macOS arm64, offline Docker Linux arm64 and Linux x86-64 each passed 148 base, 53 SB3 and 85 TRL checks and both standalone examples.
- All 57 CPU configurations on macOS passed with zero skips. The 2,629 executions include repeated tests across versions. Linux x86-64 also passed the six upstream configurations covering PureJaxRL, MAPPO, verl, NeMo RL, OpenRLHF and agent estimators.
- The [PureJaxRL tests](../../tests/compat/test_purejaxrl.py) exercise two JAX scans. The [MAPPO tests](../../tests/compat/test_mappo.py) run the shared buffer with and without ValueNorm. The [NeMo RL tests](../../tests/compat/test_nemo_rl.py) invoke the GRPO estimator and prompt statistics. These tests cover those components only.
- A precision stress test using 480 healthy NeMo RL batches on macOS produced 295 PASS and 185 UNKNOWN results. Large common offsets were deliberately overrepresented. This sample cannot estimate the frequency of abstention in production.
- [Four CUDA tests](../../tests/compat/test_cuda.py) passed on a Tesla V100 with Torch 2.8.0+cu126. Additional controls covered 28 SB3 rollouts. All nine late reward changes were localized to the planted coordinate. The optimizer guard stopped a deliberately missed callback. TRL ran on CPU. Distributed execution remains untested.

See [reproduction instructions](../../CONTRIBUTING.md#check-against-upstream-code) and [framework coverage](../frameworks.md).

## Internal blind run · 2026-12-22

The independent reviewer created and hashed the twelve synthetic inputs and the separate answer key before seeing product results. The reviewer ran the two partitions in separate Python environments. Each process had only the inputs as its data source. Both observation files were frozen before opening the key. See [case-level results](score.json) for expected and actual checks, locations, and repairs.

| Expected | Actual | Cases |
|---|---|---:|
| Healthy | PASS | 4/4 |
| Violation | FAIL | 4/4, all 5 positions exact |
| Missing evidence | UNKNOWN | 4/4 with matching reasons |

No ERROR, missed or extra locations. All four repairs passed. For the monitor case, removing the metric rechecks only the baseline. The [GRPO example](../../examples/test_grpo.py) separately tests a corrected monitor. The two GAE families exercise numeric snapshots. The other two use actual offline TRL loss inputs. This evidence covers internal controls. The labels are now included in the repository, so any replay is a regression test.

Run from the root with both environments installed.

```bash
out=$(mktemp -d)
.venv/bin/python tests/blind/run.py gae "$out"
.venv-trl/bin/python tests/blind/run.py grpo "$out"
.venv/bin/python tests/blind/score.py "$out" .venv-trl/bin/python
```
