"""Upstream trainers write logs and checkpoints where they run. Keep that out of the checkout."""

import pytest


@pytest.fixture(scope="module", autouse=True)
def scratch_directory(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(tmp_path_factory.mktemp("work"))
        yield
