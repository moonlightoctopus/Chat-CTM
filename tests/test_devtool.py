"""Tests for devtool.py, the helper behind the Makefile."""

import os
import re
import sys
from pathlib import Path

import pytest

import devtool

ROOT = Path(__file__).resolve().parent.parent


def phony_targets():
    text = (ROOT / "Makefile").read_text(encoding="utf-8")
    return re.search(r"^\.PHONY:(.*)$", text, re.M).group(1).split()


def test_help_lists_every_makefile_target():
    text = devtool.help_text()
    for target in phony_targets():
        assert f"make {target} " in text, target


def test_makefile_has_no_shell_only_syntax():
    text = (ROOT / "Makefile").read_text(encoding="utf-8")
    for bad in ("&&", "|| true", ".ONESHELL", "SHELL", "rm ", "grep ", "find ", "export "):
        assert bad not in text, bad
    recipes = [ln for ln in text.splitlines() if ln.startswith("\t")]
    assert recipes and not any(ln.startswith("\t-") for ln in recipes)


def test_venv_python_layout(tmp_path):
    p = devtool.venv_python(tmp_path)
    assert p.parent.parent == tmp_path / ".venv"
    assert p.name == ("python.exe" if os.name == "nt" else "python")


def test_too_old_gate():
    assert devtool.too_old((3, 12, 0)) is None
    assert devtool.too_old((3, 14, 1)) is None
    msg = devtool.too_old((3, 11, 9))
    assert "3.11" in msg and "3.12+" in msg
    assert devtool.too_old((2, 7)) is not None


def test_install_refuses_old_python_before_making_a_venv(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sys, "version_info", (3, 9, 0, "final", 0))
    assert devtool.install(tmp_path) == 1
    assert not (tmp_path / ".venv").exists()
    assert "too old" in capsys.readouterr().err


def test_clean_removes_outputs_and_keeps_the_rest(tmp_path):
    for d in ("htmlcov", ".pytest_cache", ".ruff_cache", "sub/__pycache__", ".venv/lib/__pycache__"):
        (tmp_path / d).mkdir(parents=True)
        (tmp_path / d / "x").write_text("x", encoding="utf-8")
    for f in (".coverage", ".coverage.host.123", "keep.py"):
        (tmp_path / f).write_text("x", encoding="utf-8")
    gone = devtool.clean(tmp_path)
    assert len(gone) == 6
    assert (tmp_path / "keep.py").exists() and (tmp_path / ".venv/lib/__pycache__/x").exists()
    assert not any((tmp_path / n).exists() for n in ("htmlcov", ".coverage", ".coverage.host.123", "sub/__pycache__"))
    assert devtool.clean(tmp_path) == []


def test_check_reports_what_is_missing(monkeypatch, capsys):
    monkeypatch.setitem(devtool.NEEDS, "x", ("os", "no_such_module_xyz"))
    assert devtool.missing("x") == ["no_such_module_xyz"]
    assert devtool.check("x") == 1
    assert "no_such_module_xyz" in capsys.readouterr().err
    monkeypatch.setitem(devtool.NEEDS, "x", ("os", "sys"))
    assert devtool.check("x") == 0


@pytest.mark.parametrize(("argv", "rc"), [(["help"], 0), ([], 0), (["clean"], 0), (["check", "nope"], 2), (["bogus"], 2)])
def test_main_dispatch(argv, rc, monkeypatch, tmp_path):
    monkeypatch.setattr(devtool, "ROOT", tmp_path)
    monkeypatch.setattr(devtool, "clean", lambda root=None: [])
    assert devtool.main(argv) == rc


def test_main_install_and_check_dispatch(monkeypatch):
    monkeypatch.setattr(devtool, "install", lambda: 7)
    assert devtool.main(["install"]) == 7
    monkeypatch.setattr(devtool, "check", lambda group: 5 if group == "dev" else 0)
    assert devtool.main(["check", "dev"]) == 5


def test_install_creates_venv_and_runs_pip(tmp_path, monkeypatch, capsys):
    (tmp_path / devtool.REQUIREMENTS).write_text("# none\n", encoding="utf-8")
    calls = []

    class FakeBuilder:
        def __init__(self, with_pip):
            calls.append(("builder", with_pip))

        def create(self, where):
            calls.append(("create", Path(where)))
            py = devtool.venv_python(tmp_path)
            py.parent.mkdir(parents=True)
            py.write_text("", encoding="utf-8")

    class Done:
        returncode = 0

    monkeypatch.setattr(devtool.venv, "EnvBuilder", FakeBuilder)
    monkeypatch.setattr(devtool.subprocess, "run", lambda cmd, check: calls.append(("run", cmd)) or Done())
    assert devtool.install(tmp_path) == 0
    assert calls[0] == ("builder", True) and calls[1] == ("create", tmp_path / ".venv")
    kind, cmd = calls[2]
    assert kind == "run" and cmd[1:4] == ["-m", "pip", "install"] and cmd[-1].endswith(devtool.REQUIREMENTS)
    assert "torch==" in capsys.readouterr().out
    calls.clear()  # second run: the venv exists, so only pip runs
    assert devtool.install(tmp_path) == 0 and [c[0] for c in calls] == ["run"]


def test_install_reports_pip_failure(tmp_path, monkeypatch, capsys):
    py = devtool.venv_python(tmp_path)
    py.parent.mkdir(parents=True)
    py.write_text("", encoding="utf-8")

    class Failed:
        returncode = 3

    monkeypatch.setattr(devtool.subprocess, "run", lambda cmd, check: Failed())
    assert devtool.install(tmp_path) == 3
    assert "pip failed" in capsys.readouterr().err


def test_torch_hint_names_the_right_wheel_for_each_machine(monkeypatch):
    monkeypatch.setattr(devtool.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(devtool.platform, "machine", lambda: "x86_64")
    assert "torch==2.2.2" in devtool.torch_install_hint() and "numpy<2" in devtool.torch_install_hint()
    monkeypatch.setattr(devtool.platform, "machine", lambda: "arm64")
    assert f"torch=={devtool.TORCH_PIN}" in devtool.torch_install_hint()
    monkeypatch.setattr(devtool.platform, "system", lambda: "Windows")
    monkeypatch.setattr(devtool.platform, "machine", lambda: "AMD64")
    assert f"torch=={devtool.TORCH_PIN} numpy" in devtool.torch_install_hint() and devtool.torch_install_hint() in devtool.help_text()
