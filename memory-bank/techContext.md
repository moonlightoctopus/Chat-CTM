# Tech Context

## Stack
- Python (this Mac: 3.14.7), PyTorch (imported by ~41 scripts), numpy. Runtime dependencies (torch, numpy) are implicit; only dev tools are pinned in `requirements-dev.txt` (ruff, pytest, pytest-cov, coverage), configured in `pyproject.toml`.
- TTS: Piper (`en_US-lessac-medium`, one voice) and Windows SAPI. Neither is verified on this Mac.
- Custom GPU kernels (`pipes_fast*.py`, `gru_fast.py`, `fma_micro.py`) compiled at start for the local GPU.
- Rust (`bitca/Cargo.toml`) for the dropped binary-grid prototype.
- Docker (`docker/Dockerfile`) for NVIDIA GPU training; Kaggle kernels (`make_kaggle*.py`, `python -m kaggle kernels push/delete`).
- `viz/` is static HTML plus a JSON frame dump.

## Environments
| Where | Role | Status (2026-12-17) |
|---|---|---|
| GPU laptop (ssh, `~/ctm`) | Trainer with queue + runner | Off; fan stuck; do not restart |
| Work computer + Docker | New trainer | Image build and GPU kernels untested |
| Kaggle | Parallel arms, 30 GPU h/week, resets Fri 17:00 local, two kernels at once | Available; never handle credentials |
| This Mac | Editing, CPU-only checks, scoring | CPU only |

## Constraints
- No GPU work on the Mac; CPU runs in the background, at most 3 at once, 4 threads each; stop only your own processes.
- Home internet was off 23:00-05:00 on the original setup; no pushes or queue changes after 22:30 there.
- Large data and checkpoints are git-ignored (`*.pt`, `*.wav`, `wav_*/`, `pilot/`, `relay_archive/`, `docker/app/`).
- Never commit as part of automated checks (`CRONS.md` rule); commits go through `/git:commit` when the operator asks.

## Dev tooling (2026-12-20, on main)
- `make test` runs pytest over `tests/` (runner, scripts, stream models/eval/data, devtool).
- Lint is red on existing code (41,746 ruff findings). Reformatting is undecided: do NOT run `make format` on existing files.
- Pending, on branch `fix/fitness-eval-no-grad` (cf0c670), not yet merged: stream.py training tests (~90% coverage), coverage floor `COV_MIN`, Intel Mac route; a second PR.

## Commands (from the docs)
```
python build_data.py --backend piper --synth --out data.pt --wavs wav_dir
python train_chat.py data.pt --iters 1500 --static --curriculum --n 256 --bs 16
python chat.py ctm_final.pt data_toy.pt --backend piper
python chat_check.py ctm_final.pt
python test_brain.py            # mechanics tests (also test_learning.py, test_consolidation.py, test_stream.py)
make help                       # make targets: install, test, coverage, lint, format, ruff, clean (plain make + devtool.py, no bash: a co-developer is on Windows; not yet run on Windows)
python docker/make_context.py   # rebuild docker/app
```
