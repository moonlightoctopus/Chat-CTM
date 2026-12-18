# Roadmap

Derived from AUTOPILOT.md / BRAIN.md as of 2026-12-17. Operator decides priority; these are open items, not commitments.

## Now
1. Restore training capacity: replace laptop fan, or get the Docker trainer running on the work computer (build image, confirm `nvidia-smi`, GPU kernels compile, run z13a). Clarify the operator's "DNS" remark.
2. Run general-data practice: z13a_general vs z13b_general_ctl (and z13c) from nUv1; judge with `evalout/general_exam.py` against nUv1 16/88 exact, 33/88 gist.

## Next
- Equal-round controls for dose-then-plain recall cycles (Check 95 shows earlier controls had half the rounds).
- Improve the ear's precision (names/new words 17% misheard; more name practice will not help).
- Held jobs: 11c8b keep-importance seed 1, 11d, 12d.

## Later
- Feedback loops in the pipes grid (delayed by a whole chunk first, to keep the parallel scan).
- Predictive (self-supervised) learning, feelings (valence from a heard "good"/"no", arousal scaling learning and memory writes, outer-loop dopamine tuning).
- Unify and document dependencies (no requirements file exists).
