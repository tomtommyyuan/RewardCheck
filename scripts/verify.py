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
    if lane not in ("base", "sb3", "trl"):
        raise SystemExit("expected base, sb3 or trl")
    os.environ.update(
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
        TRL_EXPERIMENTAL_SILENCE="1",
        OMP_NUM_THREADS="1",
    )
    if lane == "base":
        run("ruff", "format", "--check", ".")
        run("ruff", "check", ".")
        run("mypy")
        files = Path("src/rewardcheck").rglob("*.py")
        lines = sum(len(p.read_bytes().splitlines()) for p in files)
        print(f"Package lines: {lines}/2200", flush=True)
        if not 0 < lines <= 2200:
            raise SystemExit("Missing package or line budget exceeded")
    with TemporaryDirectory() as tmp:
        xml = Path(tmp) / "results.xml"
        selection = [] if lane == "base" else ["-m", lane]
        run("pytest", "-q", *selection, f"--junitxml={xml}")
        cases = ElementTree.parse(xml).findall(".//testcase")
        if not cases or any(case.find("skipped") is not None for case in cases):
            raise SystemExit("All selected cases must actually run")
    if lane != "base":
        name = "pendulum" if lane == "sb3" else "grpo"
        run("pytest", "-q", "-o", "addopts=", f"examples/test_{name}.py")


if __name__ == "__main__":
    main(sys.argv[1])
