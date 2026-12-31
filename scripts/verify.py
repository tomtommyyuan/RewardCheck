"""Run one CI lane. Fail on skipped checks, missing trainers, or excess package size."""

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree


def run(*args):
    subprocess.run([sys.executable, "-m", *args], check=True)


def main(lane):
    if lane not in ("base", "sb3", "trl", "rsl"):
        raise SystemExit("expected base, sb3, trl or rsl")
    os.environ.update(
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
        TRL_EXPERIMENTAL_SILENCE="1",
        OMP_NUM_THREADS="1",
        GIT_PYTHON_REFRESH="quiet",
    )
    if lane == "base":
        run("ruff", "format", "--check", ".")
        run("ruff", "check", ".")
        run("mypy")
        root = Path("src/rewardcheck")
        # Keep the trainer checks and the optional parity subsystem on separate budgets.
        for name, limit in (("core and CLI", 5100), ("parity", 4150)):
            files = [
                p
                for p in root.rglob("*.py")
                if (root / "parity" in p.parents) == (name == "parity")
            ]
            lines = sum(len(p.read_bytes().splitlines()) for p in files)
            print(f"{name} lines: {lines}/{limit}", flush=True)
            if not 0 < lines <= limit:
                raise SystemExit(f"Missing {name} or line budget exceeded")
    with TemporaryDirectory() as tmp:
        xml = Path(tmp) / "results.xml"
        selection = [] if lane == "base" else ["-m", lane]
        if lane == "rsl":
            selection = ["-m", "compat", "tests/compat/test_rsl_rl.py"]
        run("pytest", "-q", *selection, f"--junitxml={xml}")
        cases = ElementTree.parse(xml).findall(".//testcase")
        if not cases or any(case.find("skipped") is not None for case in cases):
            raise SystemExit("All selected cases must actually run")
    if lane in ("sb3", "trl"):
        name = "pendulum" if lane == "sb3" else "grpo"
        run("pytest", "-q", "-o", "addopts=", f"examples/test_{name}.py")


if __name__ == "__main__":
    main(sys.argv[1])
