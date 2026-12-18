# Technology Decisions

| Decision | Why | Source |
|---|---|---|
| Sound-only input, no STT, no tokenizer | Core design rule of the project | README.md |
| One Piper voice (`en_US-lessac-medium`) at three speeds | Realistic voice; speed variants test robustness | CHAT_ME.md |
| Pipes/valves grid core | Parallel scan over time makes training fast; kept as design rule | pipes.py, AUTOPILOT orders 12-14 |
| Binary brain (bitca, Rust) dropped | Operator decision 2026-12-01 | AUTOPILOT orders 15 |
| Kaggle for iteration, laptop for queue | Kaggle gives parallel arms; runs cannot be cancelled so carry timeouts | KAGGLE.md, orders 17 |
| Docker for the new work computer | Self-contained trainer with queue + resume | docker/README.md |
| Free-running exact match as the metric | Teacher-forced accuracy flatters the model | README.md |
| Paired error + clean held-out test sets | Single-run comparisons were noisy; one test leaked | AUTOPILOT 2026-12-16 |
