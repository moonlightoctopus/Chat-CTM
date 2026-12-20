# Active Context

Snapshot from the last `AUTOPILOT.md` entry (2026-12-17 17:40). Re-read `AUTOPILOT.md` and `BRAIN.md` (last Check) for anything newer.

## Current chat model
`nUc3` (per `CHAT_ME.md`, chosen 2026-12-17: chat exam 135/160, general exam 17/88; `nUv1` was 130/16). Earlier: `nUs1`, then `nUv1`.

## Blocker: training hardware
- The GPU laptop's fan is stuck (CPU 100 C, throttled to 800 MHz, then unreachable). The operator turned it off and ordered a fan.
- Do NOT queue or restart training on the laptop until the operator says the fan is fixed. Its queue still holds z13a/b/c and restarts at boot via crontab.
- Training is moving to the operator's new work computer. `docker/` was built for it (`make_context.py` -> `docker/app` ~4 GB, `Dockerfile`, `runner.py`, jobs z13a/b/c from nUv1).
  A CPU dry run of z13a passed; the image build and GPU kernels are NOT tested (Docker Desktop was not running). The operator mentioned "using DNS": meaning unclear, asked.

## Incident: final scoring ran out of memory (2026-12-20)
- Commit 119ea8c (`--self_fb`) inserted `own_letters` between `@torch.no_grad()` and `fitness_eval`, so the decorator landed on `own_letters` and final scoring kept the autograd graph. All 4 completed Spark runs died `rc -9` after `done`, with no FITNESS line. Fixed on main: 21b2f3b (PR #1, 2da5d15). `test_stream.py` now catches it.
- Lesson: when adding a function above a decorated one, check which function the decorator lands on.
- PENDING: the fix's first real GPU scoring step (job z18a_plain_after_general, run 2026-12-20-103932). Do not call it proven.
- Known, not fixed: `stream.py` removes the autosave before `final_eval`, so a crash while scoring repeats the whole training.
- The Spark's memory is shared by GPU and system, and training runs beside vLLM. Docker's accounting did not show the ~100 GiB spike, so a container `mem_limit` alone would not have stopped it. `chatctm` has no memory cap today; a cap was proposed and is on hold until that job finishes.

## Open research threads
- Dose-then-plain recall training: real but small gain after equal-round controls (about +.01 to +.02, BRAIN Check 95).
- General-data practice (z13a_general, build_gen.py, `evalout/general_exam.py`): baseline nUv1 exact 16/88, gist 33/88 (BRAIN Check 94).
- Remaining errors: spelling by ear (names, new words), "what am I doing", plurals.
- Feelings (dopamine/arousal/valence) miniatures: letter-reward learning was dropped on the real model (BRAIN Checks 54-62); other feeling ideas are not built.

## Environment note
The docs were written on Windows (`C:\Users\neilb\repo\AIs\ChatCTM`, ssh to a laptop at a LAN IP, session crons). This checkout is macOS
(`/Users/waldo/repo/chat-ctm`). Windows paths, the laptop IP and `CRONS.md` schedules are historical here; do not treat them as live targets.
Checkpoints (`*.pt`), `*.wav`, `pilot/` and `docker/app/` are git-ignored and absent from this checkout.
