import os
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["KNAPSACK_DISABLE_CLAUDE"] = "1"          # tests never reach a billed API
os.environ["KNAPSACK_DATA"] = tempfile.mkdtemp(prefix="knapsack-test-")        # and never write into the project's data folder

from knapsack.bench import Benchmark, generate_questions   # noqa: E402
from knapsack.corpus import Workspace                       # noqa: E402
from knapsack.generate import generate                      # noqa: E402


@pytest.fixture(scope="session")
def demo_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("atlas") / "workspace"
    generate(d)
    return d


@pytest.fixture(scope="session")
def ws(demo_dir):
    return Workspace.from_folder(demo_dir, name="atlas-test")


@pytest.fixture(scope="session")
def questions(ws):
    return generate_questions(ws, seed=11)


@pytest.fixture(scope="session")
def bench(ws, questions):
    return Benchmark(ws, questions)
