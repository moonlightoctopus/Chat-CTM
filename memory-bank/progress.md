# Progress

Condensed from README.md, CHAT_ME.md, BRAIN.md and AUTOPILOT.md. Detail and numbers live there.

## Timeline
- Nov 21-22: tokenless audio-in works; curriculum fixes the early plateau; comprehension-first training (CTC head) creates listening; echo / think-aloud replies fix first-letter failures.
- Nov 24-25: Piper voice; 300-exchange closed world; `ctm_final.pt` 148/300 exact at normal speed.
- Nov 27-30: always-on stream models; CA core with spontaneous firing (0.88 letter match, 40% exact normal speed).
- Dec 1: pipes/valves grid; binary brain dropped; Kaggle becomes the iteration platform.
- Dec 2-6: speech-area/motor models (`motor256`, `mp17_*`), show-your-work arithmetic (`q1C3`, `q1T4m`), `nA1`.
- Dec 10-13: hourly BRAIN CHECKs against the human brain; recall memory (`--recall_mem`), wider recall works (Check 17), hippocampal index, sleep/replay.
- Dec 14-16: strong-dose recall training then plain rounds (`nUs1`, `nUv1`); paired-error scoring; leak found in the 80-prompt ordinary test and fixed; corrected big ordinary test (nUv1 .910).
- Dec 18-20: pytest suite, Makefile, ruff config added (PR #1); `119ea8c` broke final scoring (see activeContext), fixed in 21b2f3b.
- Dec 17: general-data exam built (nUv1 exact 16/88); `nUc3` becomes the chat model; laptop fan failure; Docker trainer built.

## Established findings
- Answering, not hearing, is the bottleneck; typed-text training of the reply side helps a lot.
- Wider networks beyond a point and silent thinking steps gave no gain; beam search no gain.
- Plasticity must start at zero strength and be bounded or it collapses trained models.
- Recall memory design is sound (miniature: .99 on unseen names); the full model's weak recall was training/hearing/scale.
- Equal-round fair gain of dose-then-plain is about +.01 to +.02; diminishing returns by cycle 2-3.

## Not done / untested
- Docker image build and GPU kernels on the new GPU.
- Feedback loops in the grid (BRAIN Check 1 item 1), feelings beyond miniatures, general-language ability (exam still low).
- Lint backlog on existing code (41,746 ruff findings); reformat not decided.
- Fix for the final-scoring memory blowup (21b2f3b) has not yet had its first real GPU scoring step: job z18a_plain_after_general (run 2026-12-20-103932) is PENDING. Not proven on a GPU.
