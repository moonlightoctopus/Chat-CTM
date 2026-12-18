# Validation

- Validate that a result is real before recording it: same-size control, enough seeds, clean held-out data, equal steps (see `testing/test-writing.md`).
- Validate inputs of data builders: check dataset sizes, that prompts and replies are non-empty, and that train and held-out splits are disjoint by reply text.
- Reward and scoring are computed outside the learner (no wireheading).
- Before queueing a long run: CPU smoke test of the new flag; confirm all files the job needs exist (docker dry run pattern: `docker/check_cpu.py`).
- Verify an agent's or script's claim on disk (logs, files, md5 of synced code) before reporting it.
