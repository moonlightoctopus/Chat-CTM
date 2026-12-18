# System Patterns

## Pipeline
text -> TTS (`gen_piper.py`, `gen_sapi.ps1`, `piper_server.py`) -> cochlea log-mel, 10 ms steps (`data_pipeline.py`) -> network -> one byte of text every S steps.

## Cores (swappable)
- `ctm.py`: 3D neurons, k-nearest + long-range wiring, leaky neurons with time constants 10-600 ms, fast/slow Hebbian traces, `sleep()` keeps big changes and rewires, per-neuron gain 0.8-0.99.
- `ca.py` / `ca_persistent.py`: cellular-automaton core (a fair trial is in README).
- `pipes.py` (+ `pipes_fast*.py`, GPU kernels): "pipes and valves" grid. `h_t = a_t*h_(t-1) + (1-a_t)*in_t`, valve `a_t` set by the 3x3x3 neighbourhood below. Because a cell's own flow is never squashed inside the loop, time can be computed with a parallel scan. Known gap: no feedback loops from higher layers (BRAIN Check 1).
- `bitca/` (Rust): binary-grid prototype; dropped 2026-12-01 (AUTOPILOT standing orders 15).

## Model areas (BRAIN Check 1, ~8.5 M weights)
Speech area (GRU 1024) ~43%, hearing area (`hear_area.py`, GRU 2x384) ~22%, listening/recall memory (`listen_mem.py`, attention over earlier turns) ~19%, training-only aids ~15%, the 3D grid ~0.5% but everything goes through it.

## Training patterns
- Comprehension first: teach recognition while hearing (streaming CTC head, `train_comp.py`), then reply training (`train_chat.py`, `--inner`, `--echo`, `--text_seeds`, `--recall_mem`, `--recall_switch`).
- Replies that think out loud (counting in small steps) to avoid first-letter failures.
- Always-on streams (`stream.py`, `live.py`), spontaneous firing during training helped.
- Curriculum + per-task mastery tracking; data builders `build_*.py` and `chat_synth*.py` (one file per data generation; do not edit old ones, add a new one).
- Jobs: JSON job files in a queue directory, consumed by a runner (`linux_runner.py`, `docker/runner.py`, `laptop_agent/`); jobs autosave and resume.
- Kaggle: self-contained script kernels (`make_kaggle*.py`); runs cannot be cancelled, so each carries `timeout`, a wall-clock budget and early stop.

## Evaluation
`exam.py`, `closed_eval.py`, `chat_check.py`, `evalout/chat_exam.py`, `evalout/general_exam.py`, scorecards (`score_chat.py` on the laptop side), `evalout/table.py` for logs. Judge on unseen phrasings and free-running exact match, never teacher-forced accuracy.
