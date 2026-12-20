"""Tests for gpu_cap.py (CTM_GPU_FRACTION) and the memory caps in docker-compose.yaml.  No GPU needed: torch.cuda is replaced."""

import re
from pathlib import Path
from unittest import mock

import pytest

import gpu_cap

COMPOSE = Path(__file__).resolve().parent.parent / "docker-compose.yaml"


@pytest.fixture
def cuda():
    with (
        mock.patch.object(gpu_cap.torch.cuda, "is_available", return_value=True),
        mock.patch.object(gpu_cap.torch.cuda, "set_per_process_memory_fraction") as cap,
    ):
        yield cap


@pytest.mark.parametrize("value", [None, "", "  "])
def test_unset_or_empty_sets_no_cap(cuda, monkeypatch, value):
    if value is None:
        monkeypatch.delenv("CTM_GPU_FRACTION", raising=False)
    else:
        monkeypatch.setenv("CTM_GPU_FRACTION", value)
    assert gpu_cap.apply_gpu_fraction() is None
    cuda.assert_not_called()


@pytest.mark.parametrize(("value", "expected"), [("0.30", 0.3), ("1", 1.0), ("1.0", 1.0)])
def test_valid_value_sets_cap_once(cuda, monkeypatch, value, expected):
    monkeypatch.setenv("CTM_GPU_FRACTION", value)
    assert gpu_cap.apply_gpu_fraction() == expected
    cuda.assert_called_once_with(expected)


@pytest.mark.parametrize("value", ["abc", "0", "-0.5", "1.5", "nan", "inf"])
def test_invalid_value_fails_fast(cuda, monkeypatch, value):
    monkeypatch.setenv("CTM_GPU_FRACTION", value)
    with pytest.raises(SystemExit, match="CTM_GPU_FRACTION"):
        gpu_cap.apply_gpu_fraction()
    cuda.assert_not_called()


def test_no_cuda_sets_no_cap(monkeypatch):
    monkeypatch.setenv("CTM_GPU_FRACTION", "0.30")
    with (
        mock.patch.object(gpu_cap.torch.cuda, "is_available", return_value=False),
        mock.patch.object(gpu_cap.torch.cuda, "set_per_process_memory_fraction") as cap,
    ):
        assert gpu_cap.apply_gpu_fraction() is None
    cap.assert_not_called()


def _chatctm_block():
    """The text of the `chatctm:` service (no YAML parser is a dependency, so slice by indentation)."""
    text = COMPOSE.read_text(encoding="utf-8")
    match = re.search(r"^  chatctm:\n((?:    .*\n|\n)+)", text, re.M)
    assert match, "service chatctm not found"
    return match.group(1)


def test_compose_chatctm_memory_caps():
    block = _chatctm_block()
    assert re.search(r"^    mem_limit: \$\{CTM_MEM_LIMIT:-14g\}", block, re.M)
    assert re.search(r"^    memswap_limit: \$\{CTM_MEM_LIMIT:-14g\}", block, re.M)
    assert re.search(r"^    oom_score_adj: 1000\b", block, re.M)
    assert re.search(r"^      CTM_GPU_FRACTION: \$\{CTM_GPU_FRACTION:-0\.30\}", block, re.M)
