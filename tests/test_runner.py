"""Tests for docker/runner.py (the container's job runner), with tiny stand-in files.  No GPU, no Docker, no real training."""

import importlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

POSIX = os.name == "posix"


@pytest.fixture
def rn(tmp_path, monkeypatch):
    """docker/runner.py imported fresh with its three folders under tmp_path."""
    for name, folder in (("CTM_APP", "app"), ("CTM", "ctm"), ("CTM_DATA", "data")):
        (tmp_path / folder).mkdir()
        monkeypatch.setenv(name, str(tmp_path / folder))
    (tmp_path / "app" / "run").mkdir()
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parent.parent / "docker"))
    sys.modules.pop("runner", None)
    mod = importlib.import_module("runner")
    mod.tmp = tmp_path
    yield mod
    sys.modules.pop("runner", None)


def names(folder):
    return sorted(p.name for p in Path(folder).iterdir())


def put(path, text="x"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def queue_job(rn, name, init, out, extra=()):
    args = ["train", "--init", init, "--data", "data_a.pt", *extra, "--out", out]
    put(f"{rn.APP}/seed/queue/{name}.json", json.dumps({"action": "stream", "args": args}))


def test_has_wants_a_non_empty_file(rn, tmp_path):
    put(tmp_path / "full", "x")
    put(tmp_path / "empty", "")
    assert rn.has(str(tmp_path / "full")) is True
    assert rn.has(str(tmp_path / "empty")) is False
    assert rn.has(str(tmp_path / "absent")) is False
    assert rn.has(str(tmp_path)) is False  # a folder is not a data file


def test_missing_files_looks_in_the_image_and_the_data_folder(rn):
    put(f"{rn.RUN}/in_image.json")
    put(f"{rn.DATA}/in_data.pt")
    put(f"{rn.DATA}/empty.pt", "")
    args = ["train", "--data", "in_data.pt,empty.pt", "--cot", "in_image.json", "--out", "x.pt"]
    assert rn.missing_files(args) == ["empty.pt"]
    assert rn.missing_files(["train", "--out", "x.pt"]) == []


def test_check_accepts_a_model_an_earlier_job_makes(rn):
    queue_job(rn, "j1", "out/m1.pt", "out/m2.pt")
    queue_job(rn, "j2", "out/m2.pt", "out/m3.pt")
    put(f"{rn.DATA}/data_a.pt")
    assert rn.check() == ["pilot/m1.pt"]
    put(f"{rn.DATA}/pilot/m1.pt", "model")
    assert rn.check() == []
    assert rn.check.__doc__


def test_check_names_a_missing_data_file(rn):
    queue_job(rn, "j1", "out/m1.pt", "out/m2.pt", extra=["--data2", "data_b.pt"])
    put(f"{rn.DATA}/data_a.pt")
    put(f"{rn.DATA}/pilot/m1.pt")
    assert rn.check() == ["data_b.pt"]


def test_run_folder_is_kept_across_calls_and_honours_ctm_run(rn, monkeypatch):
    monkeypatch.setenv("CTM_RUN", "my-run")
    first = rn.run_folder()
    assert first == f"{rn.ROOT}/my-run"
    monkeypatch.setenv("CTM_RUN", "another")
    assert rn.run_folder() == first  # a restart finds its own folder again


def test_run_folder_defaults_to_a_dated_name(rn, monkeypatch):
    monkeypatch.delenv("CTM_RUN", raising=False)
    name = Path(rn.run_folder()).name
    assert time.strptime(name, "%Y-%m-%d-%H%M%S")


@pytest.mark.skipif(not POSIX, reason="the runner is Linux-only: symlinks and chown")
def test_prepare_seeds_once_and_links_data(rn):
    queue_job(rn, "j1", "out/m1.pt", "out/m2.pt")
    put(f"{rn.DATA}/data_a.pt")
    put(f"{rn.DATA}/pilot/m1.pt", "model")
    h = rn.prepare()
    assert h == rn.H and all(Path(h, d).is_dir() for d in ("done", "failed", "logs"))
    assert Path(rn.RUN, "data_a.pt").is_symlink() and Path(rn.RUN, "out").is_symlink()
    assert Path(rn.RUN, "out").resolve() == Path(h, "out").resolve()
    assert Path(h, "out/m1.pt").exists() and Path(h, "queue/j1.json").exists()
    Path(h, "queue/j1.json").unlink()  # a finished job must not come back after a restart
    assert rn.prepare() == h
    assert not Path(h, "queue/j1.json").exists()


def test_give_to_owner_without_chown_is_a_no_op(rn, monkeypatch):
    monkeypatch.delattr(os, "chown", raising=False)
    assert rn.give_to_owner(str(rn.tmp)) is None


@pytest.mark.skipif(not POSIX, reason="chown")
def test_give_to_owner_hands_folders_to_the_output_owner(rn, monkeypatch):
    h = Path(rn.ROOT) / "run1"
    for d in ("", "queue", "done", "failed", "logs", "out"):
        (h / d).mkdir(parents=True, exist_ok=True)
    seen = []
    monkeypatch.setattr(os, "chown", lambda p, u, g: seen.append((str(p), u, g)))
    rn.give_to_owner(str(h))
    owner = Path(rn.ROOT).stat()
    assert len(seen) == 6 and all(s[1:] == (owner.st_uid, owner.st_gid) for s in seen)


def test_say_prints_and_appends_to_the_run_log(rn, capsys):
    rn.H = str(rn.tmp / "ctm")
    rn.say("started", "j1", 3)
    assert "started j1 3" in capsys.readouterr().out
    assert (rn.tmp / "ctm" / "runner.log").read_text(encoding="utf-8").endswith("started j1 3\n")


def test_gpu_ready_needs_nvidia_smi_that_succeeds(rn, monkeypatch):
    monkeypatch.setattr(rn.shutil, "which", lambda n: None)
    assert rn.gpu_ready() is False
    monkeypatch.setattr(rn.shutil, "which", lambda n: "/usr/bin/nvidia-smi")
    for code, want in ((0, True), (9, False)):
        monkeypatch.setattr(rn.subprocess, "run", lambda *a, code=code, **k: subprocess.CompletedProcess(a, code))
        assert rn.gpu_ready() is want


@pytest.mark.skipif(not POSIX, reason="PATH and LD_LIBRARY_PATH use ':'")
def test_gpu_env_finds_the_kernel_compiler_in_both_layouts(rn, tmp_path):
    for i, layout in enumerate(("cuda_nvrtc/lib/libnvrtc.so.12", "cu13/lib/libnvrtc.so.13")):
        site = tmp_path / f"site{i}"
        put(site / "nvidia" / layout)
        env = rn.gpu_env(str(site))
        want = str(site / "nvidia" / layout).rsplit("/", 1)[0]
        assert env["PATH"].split(":")[0] == want and env["LD_LIBRARY_PATH"] == want
        assert env["PYTHONUNBUFFERED"] == "1"
    bare = rn.gpu_env(str(tmp_path / "nothing"))
    assert bare.get("LD_LIBRARY_PATH") == os.environ.get("LD_LIBRARY_PATH")  # no compiler found: nothing added


def test_kernel_error_returns_the_tail_of_stderr_or_none(rn, monkeypatch):
    queue_job(rn, "j1", "out/m1.pt", "out/m2.pt", extra=["--ca_c", "8", "--ca_g", "12", "--fast_impl", "4", "--pmath", "fp"])
    seen = {}

    def fake(cmd, **kw):
        seen["code"] = cmd[-1]
        return subprocess.CompletedProcess(cmd, seen["rc"], stdout="", stderr="boom " * 1000 if seen["rc"] else "")

    monkeypatch.setattr(rn.subprocess, "run", fake)
    seen["rc"] = 0
    assert rn.kernel_error() is None
    assert "load4(8, 12, 'fp', ver=4)" in seen["code"]
    seen["rc"] = 1
    err = rn.kernel_error()
    assert len(err) == 1500 and err.endswith("boom")
    monkeypatch.setattr(rn.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 3, stdout="", stderr=""))
    assert rn.kernel_error() == "exit 3"


def test_report_says_what_is_ready(rn, monkeypatch, capsys):
    queue_job(rn, "j1", "out/m1.pt", "out/m2.pt")
    monkeypatch.setattr(rn, "gpu_ready", lambda: False)
    assert rn.report() == 1
    out = capsys.readouterr().out
    assert "MISSING or empty: data_a.pt pilot/m1.pt" in out and "GPU: NOT visible" in out and "not tried without a GPU" in out
    put(f"{rn.DATA}/data_a.pt")
    put(f"{rn.DATA}/pilot/m1.pt")
    monkeypatch.setattr(rn, "gpu_ready", lambda: True)
    monkeypatch.setattr(rn, "kernel_error", lambda: None)
    assert rn.report() == 0
    out = capsys.readouterr().out
    assert "files: all present" in out and "GPU: visible" in out and "compile and load" in out
    monkeypatch.setattr(rn, "kernel_error", lambda: "bad kernel")
    assert rn.report() == 1
    assert "FAILED: bad kernel" in capsys.readouterr().out


def test_main_stops_when_files_are_missing(rn):
    queue_job(rn, "j1", "out/m1.pt", "out/m2.pt")
    with pytest.raises(SystemExit) as e:
        rn.main()
    assert "data_a.pt" in str(e.value)


class Stop(Exception):
    pass


def start_main(rn, monkeypatch, jobs, rcs, gpu=True):
    """main() with prepare/subprocess/sleep faked: runs until the queue is empty and it would sleep (Stop)."""
    h = rn.tmp / "ctm" / "run1"
    for d in ("queue", "done", "failed", "logs"):
        (h / d).mkdir(parents=True)
    for j in jobs:
        put(h / "queue" / f"{j}.json", json.dumps({"args": ["train", "--out", f"{j}.pt"]}))
    monkeypatch.setattr(rn, "check", lambda: [])
    monkeypatch.setattr(rn, "prepare", lambda: setattr(rn, "H", str(h)) or str(h))
    monkeypatch.setattr(rn, "gpu_ready", lambda: gpu)
    calls = []

    def call(cmd, **kw):
        calls.append(cmd)
        kw["stdout"].write("log line\n")
        return rcs.pop(0)

    sleeps = []

    def sleep(s):
        sleeps.append(s)
        if len(sleeps) > 6:
            raise Stop

    monkeypatch.setattr(rn.subprocess, "call", call)
    monkeypatch.setattr(rn.time, "sleep", sleep)
    return h, calls, sleeps


def test_main_runs_jobs_in_name_order_and_moves_finished_ones(rn, monkeypatch):
    h, calls, sleeps = start_main(rn, monkeypatch, ["b", "a"], [0, 0])
    with pytest.raises(Stop):
        rn.main()
    assert [c[-1] for c in calls] == ["a.pt", "b.pt"]
    assert sorted(names(h / "done")) == ["a.json", "b.json"] and not names(h / "queue")
    assert (h / "logs" / "a.log").read_text(encoding="utf-8") == "log line\n"
    log = (h / "runner.log").read_text(encoding="utf-8")
    assert "started a" in log and "finished a rc 0" in log and "waiting: no jobs" in log
    assert sleeps and all(s == 30 for s in sleeps)


def test_main_retries_a_failing_job_then_gives_up_after_three(rn, monkeypatch):
    h, calls, sleeps = start_main(rn, monkeypatch, ["a"], [1, 1, 1])
    with pytest.raises(Stop):
        rn.main()
    assert len(calls) == 3
    assert names(h / "failed") == ["a.json"] and not names(h / "done")
    assert "gave up on a" in (h / "runner.log").read_text(encoding="utf-8")


def test_main_recovers_when_a_retry_succeeds(rn, monkeypatch):
    h, calls, _ = start_main(rn, monkeypatch, ["a"], [1, 0])
    with pytest.raises(Stop):
        rn.main()
    assert len(calls) == 2 and names(h / "done") == ["a.json"]


def test_main_waits_while_no_gpu_is_visible(rn, monkeypatch):
    h, calls, _ = start_main(rn, monkeypatch, ["a"], [], gpu=False)
    with pytest.raises(Stop):
        rn.main()
    assert calls == [] and names(h / "queue") == ["a.json"]
    log = (h / "runner.log").read_text(encoding="utf-8")
    assert log.count("waiting: no GPU visible") == 1  # said once, not every 30 s


def test_entry_point_runs_report_for_check(rn):
    script = Path(__file__).resolve().parent.parent / "docker" / "runner.py"
    env = dict(os.environ, CTM_APP=str(rn.tmp / "app"), CTM_DATA=str(rn.tmp / "data"), PATH=str(rn.tmp))  # no jobs, no nvidia-smi on PATH
    done = subprocess.run([sys.executable, str(script), "--check"], capture_output=True, text=True, encoding="utf-8", env=env, check=False)
    assert done.stdout.splitlines() == ["files: all present", "GPU: NOT visible", "GPU kernels: FAILED: not tried without a GPU"]
    assert done.returncode == 1
