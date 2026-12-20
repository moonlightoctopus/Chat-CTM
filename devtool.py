"""Small helper for the Makefile, so no recipe needs a shell.  Standard library only; runs the same without make:

    python devtool.py help | clean | install | check dev | check torch

Windows has no make by default: every Makefile target is one plain command, listed in README.md under "Developer commands"."""

import importlib.util
import os
import platform
import shutil
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MIN_PY = (3, 12)  # the Docker image runs 3.12 and the code uses 3.12-only syntax
REQUIREMENTS = "requirements-dev.txt"
TORCH_PIN = "2.14.1"  # what docker/Dockerfile installs (TORCH_VERSION)
NEEDS = {"dev": ("ruff", "pytest", "pytest_cov", "coverage"), "torch": ("torch", "numpy")}
CLEAN_DIRS = ("htmlcov", ".pytest_cache", ".ruff_cache")
CLEAN_FILES = (".coverage",)

HELP = (
    (
        "Setup",
        (
            ("help", "this list (the default target)"),
            ("install", "create .venv and install the dev tools (pinned in requirements-dev.txt)"),
            ("check-dev", "check that ruff, pytest and pytest-cov can be imported"),
            ("check-torch", "check that torch and numpy can be imported (installed by hand, see README)"),
        ),
    ),
    (
        "Testing",
        (
            ("test", "run the tests (pytest; the script-style test_*.py at the top level run as subprocesses)"),
            ("coverage", "run the tests with line coverage: terminal report with missing lines, HTML in htmlcov/"),
        ),
    ),
    (
        "Code Quality",
        (
            ("lint", "ruff check, read-only"),
            ("format", "ruff format, WRITES to every file it would change"),
            ("ruff", "ruff check plus ruff format --check, read-only (the pre-commit gate)"),
        ),
    ),
    ("Cleanup", (("clean", "remove coverage output and tool caches (never .venv or results)"),)),
)


def torch_install_hint() -> str:
    """The pip command that installs torch for the tests.  Intel Macs have no wheel newer than 2.2.2 (which needs numpy<2)."""
    py = venv_python(Path())
    if platform.system() == "Darwin" and platform.machine() == "x86_64":
        return f'{py} -m pip install torch==2.2.2 "numpy<2"'
    return f"{py} -m pip install torch=={TORCH_PIN} numpy"


def venv_python(root: Path = ROOT) -> Path:
    """The venv interpreter: Scripts/python.exe on Windows, bin/python elsewhere."""
    return root / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def help_text() -> str:
    lines = ["Usage: make <target>      (PYTHON=... overrides the interpreter)", ""]
    for group, rows in HELP:
        lines.append(f"{group}:")
        lines.extend(f"  make {name:<12} {text}" for name, text in rows)
        lines.append("")
    lines.append("Torch is not in requirements-dev.txt.  After 'make install' add it once:")
    lines.append(f"  {torch_install_hint()}")
    return "\n".join(lines)


def too_old(version: tuple[int, ...]) -> str | None:
    """None when this Python is new enough, else the message to print BEFORE any venv is created."""
    if tuple(version[:2]) >= MIN_PY:
        return None
    want = ".".join(map(str, MIN_PY))
    have = ".".join(map(str, version[:2]))
    hint = {
        "nt": "Install it from https://www.python.org/downloads/ or: winget install Python.Python.3.12",
        "posix": "Install it with your package manager (macOS: brew install python@3.12) or from https://www.python.org/downloads/",
    }.get(os.name, "Install it from https://www.python.org/downloads/")
    return f"ERROR: Python {have} is too old (need {want}+). A venv built on it would be broken.\n       {hint}\n       Then run: make install SYS_PYTHON=<path to the new python>"


def clean(root: Path = ROOT) -> list[Path]:
    """Remove coverage output, tool caches and __pycache__ folders.  Returns what it removed."""
    gone = []
    for name in CLEAN_DIRS:
        if (root / name).is_dir():
            shutil.rmtree(root / name)
            gone.append(root / name)
    for pat in (*CLEAN_FILES, ".coverage.*"):
        for f in root.glob(pat):
            f.unlink()
            gone.append(f)
    for d in root.rglob("__pycache__"):
        if ".venv" in d.relative_to(root).parts or not d.is_dir():
            continue
        shutil.rmtree(d)
        gone.append(d)
    return gone


def missing(group: str) -> list[str]:
    return [m for m in NEEDS[group] if importlib.util.find_spec(m) is None]


def check(group: str) -> int:
    lacking = missing(group)
    if not lacking:
        print(f"ok: {', '.join(NEEDS[group])} import")
        return 0
    fix = "make install" if group == "dev" else torch_install_hint()
    print(f"ERROR: cannot import {', '.join(lacking)} with {sys.executable}.\n       Run: {fix}", file=sys.stderr)
    return 1


def install(root: Path = ROOT) -> int:
    err = too_old(sys.version_info)
    if err:
        print(err, file=sys.stderr)
        return 1
    py = venv_python(root)
    if not py.exists():
        print(f"creating {root / '.venv'}")
        venv.EnvBuilder(with_pip=True).create(root / ".venv")
    done = subprocess.run([str(py), "-m", "pip", "install", "-r", str(root / REQUIREMENTS)], check=False)
    if done.returncode:
        print("ERROR: pip failed, see above.", file=sys.stderr)
        return done.returncode
    print(f"\ninstalled the dev tools into {root / '.venv'}\nnext, once:  {torch_install_hint()}")
    return 0


def main(argv: list[str]) -> int:
    cmd = argv[0] if argv else "help"
    if cmd == "help":
        print(help_text())
        return 0
    if cmd == "clean":
        gone = clean()
        print(f"removed {len(gone)} item(s)")
        return 0
    if cmd == "install":
        return install()
    if cmd == "check" and len(argv) == 2 and argv[1] in NEEDS:
        return check(argv[1])
    print(f"usage: python devtool.py help | clean | install | check {{{'|'.join(NEEDS)}}}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
