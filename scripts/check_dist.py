"""Check a local wheel and sdist from a clean build. Requires uv and Python 3.11."""

import subprocess
import tarfile
import tempfile
import zipfile
from email import message_from_string
from pathlib import Path

SMOKE = """
import importlib.metadata as md
import importlib.util as util
import sys
from pathlib import Path
import rewardcheck, rewardcheck.sb3, rewardcheck.trl
assert Path(rewardcheck.__file__).is_relative_to(sys.prefix)
assert all('extra ==' in req for req in md.requires('rewardcheck') or ())
for name in ('torch', 'stable_baselines3', 'trl', 'transformers'):
    assert util.find_spec(name) is None, name
"""


def check(file):
    readme = Path("README.md").read_bytes()
    if file.suffix == ".whl":
        with zipfile.ZipFile(file) as wheel:
            paths = wheel.namelist()
            (meta,) = (p for p in paths if p.endswith(".dist-info/METADATA"))
            info = meta.removesuffix("METADATA")
            metadata = wheel.read(meta)
            license_text = wheel.read(info + "licenses/LICENSE")
    else:
        with tarfile.open(file) as sdist:
            root = file.name.removesuffix(".tar.gz")
            paths = [path.split("/", 1)[-1] for path in sdist.getnames()]
            metadata = sdist.extractfile(f"{root}/PKG-INFO").read()
            license_text = sdist.extractfile(f"{root}/LICENSE").read()
            assert sdist.extractfile(f"{root}/README.md").read() == readme
    assert license_text == Path("LICENSE").read_bytes()
    headers = message_from_string(metadata.decode("utf-8"))
    assert headers["License-Expression"] == "Apache-2.0"
    assert headers.get_all("License-File") == ["LICENSE"]
    assert headers["Description-Content-Type"] == "text/markdown"
    assert headers.get_payload().strip() == readme.decode("utf-8").strip()
    expected = {p.name for p in Path("src/rewardcheck").glob("*.py")}
    assert {Path(p).name for p in paths if p.endswith(".py")} == expected
    for path in paths:
        if path.startswith(("rewardcheck/", "src/rewardcheck/")):
            assert path.endswith(".py")
        elif file.suffix == ".whl":
            assert path.startswith(info)
        else:
            assert path in {".gitignore", "pyproject.toml", "PKG-INFO", "LICENSE", "README.md"}
    with tempfile.TemporaryDirectory() as root:
        python = Path(root, "env/bin/python")
        subprocess.run(["uv", "venv", "--python", "3.11", "env"], check=True, cwd=root)
        subprocess.run(
            ["uv", "pip", "install", "--python", python, file.resolve()], check=True, cwd=root
        )
        subprocess.run([python, "-I", "-c", SMOKE], check=True, cwd=root)
    print("Verified", file)


if __name__ == "__main__":
    for pattern in ("*.whl", "*.tar.gz"):
        (artifact,) = Path("dist").glob(pattern)
        check(artifact)
