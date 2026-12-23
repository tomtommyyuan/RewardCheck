"""Time both public examples in isolated, already-installed Python environments."""

import argparse
import json
import os
import platform
import statistics
import subprocess
import time
from hashlib import sha256
from pathlib import Path


def measure(python, example):
    cmd = [python, "-m", "pytest", "-q", "-o", "addopts=", example]
    seconds = []
    for _ in range(20):
        start = time.perf_counter()
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        seconds.append(round(time.perf_counter() - start, 6))
    return {
        "example": example.name,
        "sha256": sha256(example.read_bytes()).hexdigest(),
        "seconds": seconds,
        "p50": statistics.median(seconds),
        "p95": sorted(seconds)[18],
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("sb3_python", type=Path)
    cli.add_argument("trl_python", type=Path)
    args = cli.parse_args()
    os.environ.update(
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        PYTHONHASHSEED="0",
    )
    data = {
        "platform": platform.platform(),
        "sb3": measure(args.sb3_python, Path("examples/test_pendulum.py")),
        "trl": measure(args.trl_python, Path("examples/test_grpo.py")),
    }
    print(json.dumps(data, indent=2))
