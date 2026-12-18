# Conventions

- Logs are append-only and dated: add a short timestamped entry to `AUTOPILOT.md`; add numbered "Check N" sections and experiment rows to `BRAIN.md`. Newest last.
- Model names are short unique IDs (`nUv1`, `nUc3`); job names `z9a_dose_cycle2`. Never reuse.
- Point `CHAT_ME.md` at a new chat model only with a stated reason (exam numbers).
- Git: never `git add -A` or `commit -a`; commit by explicit pathspec via `/git:commit`; no push without authorization. Automated checks never commit.
- Secrets: never read or echo Kaggle credentials, `.env` or tokens. Use environment variables.
- Do not touch the GPU trainer's queue or restart training while `activeContext.md` says it is blocked.
- Large artefacts (`*.pt`, `*.wav`, `docker/app/`) stay out of git.
- `memory-bank/` itself is read-only unless the operator orders an update.
