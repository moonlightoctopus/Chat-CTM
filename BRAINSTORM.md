# What can be done next (brainstorm, 2026-12-24 01:10)

Facts that shape the choice:
- More neurons never hurt, but gains were small (+3..+6 on an 88-item test). Size alone is not the lever.
- Scores plateau around the same level whatever recipe: nUc3 ordinary .896, general exam 10-17/88. The weakest skill is hearing UNFAMILIAR words and using what was said.
- Spark runs ~17,000 steps per 2.5 h; Kaggle 6,000 steps per 1.5-2 h. Home internet is off 23:00-05:00, so night work is CPU-only here.
- Honest self-signal (agreement of own ear and memory, no confidence term) lifted spelling in the miniature .04 -> .15; the 3000-step runs are testing whether it keeps climbing.

## Ideas, ranked by (expected gain x chance it works) / cost

1. **Top-down feedback into the grid (BRAIN gap 1).** The top layer's state, delayed by one chunk, is added to the ear face of the next chunk (zero-initialised: a warm-started model behaves exactly as before). Gives expectation -> perception (predictive coding): the speech area's guess of what comes next can sharpen the hearing of an unfamiliar word. Needs the PyTorch path only (the fast core runs a whole stream at once, so Spark runs would need a chunked fast core; Kaggle T4 uses the PyTorch path anyway). Test: Kaggle pair, equal steps, same seeds, general exam + hear-ctc on unseen words.
2. **Learn from the user's score (-10..10).** Ratings are already saved. Next: replay rated replies: positive = imitate reply, negative = push the reply down, weight |score|/10, small learning rate, pulled back to the start weights (`--keep`) so a few ratings cannot wipe the model. Needs the question's sound again (Piper, local). First test with synthetic ratings from the exam checker as a stand-in user.
3. **Reflection with the own-ear signal in the full model.** After it answers, it hears its own answer (efference copy exists) and the hearing head + memory say how well that reply fits the question; used only as a weighting of a later practice round (never as a step-by-step reward: wireheading rule). Wait for the 3000-step miniature verdict first.
4. **Sleep replay.** Store the conversations of the day (question sound + reply + score); at night replay them mixed with old practice, with `--keep`. Needs 2 first. Brain analogue: hippocampus to cortex.
5. **Per-place weights (gap 9).** Same weights everywhere is why the grid is 0.5% of the model. Cheap test: a second small learned per-cell scale/bias on the valve (already `cell` for inflow; add `cell_valve`). Low cost, low risk.
6. **Equal-step Spark pair for the grid and both growths** (needs image rebuild with the grow_pipes fixes, restart only between jobs).
7. **Spark container stops**: add a watchdog line to runner.log with free memory at start of each job, to see whether the 14g cap kills it.
8. **Self-practice by speaking and re-hearing (gap 8)**: it speaks a reply, the Piper voice says it, the model hears it back; agreement between what it meant and what it heard = honest signal. Needs Piper in the loop, CPU/local only.
9. **Excitatory/inhibitory split (gap 7)**: low priority.

## What I will do tonight (CPU only, no push)
- Build 1 behind a flag (`--topdown`), prove it is exactly the old model at zero weights, and that training (parallel) and live (step by step) agree. Add a tiny CPU smoke run. Prepare the Kaggle arms file so a pilot can go at 05:00 when the internet is back.
- Write down the test for 2 (rating replay) so it is ready.
