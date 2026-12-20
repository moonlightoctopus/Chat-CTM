"""Runs the repo's script-style tests (plain scripts that assert and print a pass line) as subprocesses, so `make test` covers them.

Left out, because they need files that are not in git (trained models):
  test_learning.py       reads ctm_cur.pt
  test_consolidation.py  reads soup_static.pt"""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ["test_brain.py", "test_stream.py", "docker/test_runner.py"]


@pytest.mark.parametrize("script", SCRIPTS)
def test_script_passes(script):
    done = subprocess.run([sys.executable, script], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", timeout=600, check=False)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]


def test_every_runnable_script_test_is_listed():
    left_out = {"test_learning.py", "test_consolidation.py"}
    found = {p.name for p in ROOT.glob("test_*.py")} | {"docker/" + p.name for p in (ROOT / "docker").glob("test_*.py")}
    assert found - left_out == set(SCRIPTS)
