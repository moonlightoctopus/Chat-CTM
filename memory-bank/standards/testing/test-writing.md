# Testing Standards

## What exists
- Mechanics tests, plain scripts run with `python`: `test_brain.py` (geometry drift, sleep, rewiring), `test_learning.py`, `test_consolidation.py`, `test_stream.py`. Pytest is configured in `pyproject.toml`; run `make test` (tests in `tests/`, `make coverage` for coverage).
- Model exams: `exam.py`, `closed_eval.py`, `chat_check.py`, `evalout/chat_exam.py`, `evalout/general_exam.py`, scorecards, `evalout/check_*.py`, `evalout/ablate_*.py`.

## Rules for experiments (these are the real tests)
- Never claim a gain without a same-size control; use more than one seed when the gap is small.
- Compare only inside one scoring call; scores shift about .02 with threads/batching.
- Use the free-running exact-match metric, not teacher-forced accuracy.
- Held-out sets must not appear in training data (the 80-prompt ordinary set leaked 9 maths prompts; use the cleaned sets). Check for leaks before trusting a score (`evalout/check_leak.py`).
- Equal rounds/steps between arms; report step counts.
- Check the scoring data covers every task kind (the big test once lacked counting-aloud entries and sums scored .04).
- Unique model names per run; do not reuse a name (nUn1 and nUv1 were overwritten once).
- Smoke-test any new training flag on CPU before queueing it.

## Writing a new mechanics test
Follow `test_brain.py`: seed with `torch.manual_seed(0)`, small `n`, assert behaviour, print a pass line. Test first, then the code.
