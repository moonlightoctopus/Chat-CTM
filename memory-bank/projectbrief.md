# Project Brief: ChatCTM

ChatCTM ("Continuous 3D Model") is a research project: a chat model that never sees tokens.
Text is spoken by TTS (Piper or SAPI), turned into a log-mel "cochlea" stream (10 ms steps), and fed to a recurrent network of
neurons living in 3D. The network writes a text reply one byte every few steps while it keeps running. There is no speech-to-text anywhere.

## Goal
Build a brain-inspired, always-on, sound-in / text-out chat model, and learn which brain features (recall memory, sleep, feelings such as
dopamine/arousal, feedback loops) measurably help, each judged against a same-size control.

## Design rules (from the operator; hard constraints)
- Neurons live in 3D; continuous sound-only input at chat time; text output.
- Runs continuously (always-on); neurons change during use and in sleep/downtime.
- Neurons dampen what they receive (gain < 1); free recurrence allowed.
- Keep the pipes/valves grid core (`pipes.py`).
- Typed text is only a training aid for the reply side; it is never an input at chat time.
- Reward is computed OUTSIDE the learner (wireheading rule).

## Scope
In: model code (`ctm.py`, `ca.py`, `pipes.py`, `stream.py`, `hear_area.py`, `listen_mem.py`), data builders (`build_*.py`, `chat_synth*.py`),
training (`train_*.py`), evaluation (`exam.py`, `evalout/`), Kaggle and Docker training runners, a Rust binary-grid prototype (`bitca/`), and a viewer (`viz/`).
Out: typed-token input, speech-to-text, production serving.

## Source of truth
State lives in long running logs, not here: `AUTOPILOT.md` (dated agent log), `BRAIN.md` (numbered brain-vs-model checks and experiments table),
`CHAT_ME.md` (newest chat model and how to chat), `README.md` (findings), `CRONS.md`, `KAGGLE.md`, `docker/README.md`.
This memory bank only summarises and points at them.
