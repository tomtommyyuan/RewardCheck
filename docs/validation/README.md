# Internal blind run · 2026-12-22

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
