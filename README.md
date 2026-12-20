# ChatCTM - Continuous 3D Model

A chat model that never sees tokens. Text -> TTS speech -> "cochlea" (log-mel, 10 ms steps) -> a recurrent
network of neurons living in 3D -> text reply (one byte every 4 steps while the network keeps running).
There is no speech-to-text anywhere.

| Idea | Where |
|---|---|
| A. 3D neurons; wiring = k-nearest in space + a few long-range shortcuts; edge strength falls off with distance | `ctm.py` `pos()`, `edge_weights()` |
| B. Continuous input; leaky neurons with time constants from 10 ms to ~600 ms | `ctm.py` `step()`, `data_pipeline.py` |
| C. Changes during use, kept or erased in downtime | fast Hebbian trace `H`, slow trace `P`, `dpos` (neurons drift with co-firing); `sleep()` keeps the biggest changes, erases the rest, rewires |
| D. Neurons dampen what they receive (gain 0.8-0.99) | `gain()` |
| E. Free recurrence (loops, self-connections) | edges are arbitrary (src, dst) pairs |

## Files
- `ctm.py` model; `train_chat.py` training (curriculum, geo/sleep, plasticity switch); `data_pipeline.py` TTS + cochlea
- `toy_chat.py` (45 exchanges), `chat_synth.py` (294 exchanges); `build_data.py` makes a dataset (`--toy`, `--synth`, `--pairs file.jsonl`)
- `make_kaggle.py` builds a self-contained Kaggle script kernel; push with `python -m kaggle kernels push -p <dir>`
- `test_brain.py` mechanics tests for geometry drift / sleep / rewiring; `run_poc.py`, `soup.py` the first tone-order proof of concept

## Developer commands (make)

One-time setup (Python 3.12 or newer; `make install` refuses an older one before it creates anything):

```
make install                                   # creates .venv, installs ruff, pytest, pytest-cov (pinned in requirements-dev.txt)
.venv/bin/python -m pip install torch==2.14.1 numpy      # Windows: .venv\Scripts\python.exe -m pip install ...  (CPU is enough for the tests)
```

**Intel Mac (macOS x86_64): torch 2.14.1 has no wheel for it.** The newest is 2.2.2, which needs Python 3.12 or older and `numpy<2`. Two routes, both tested:

1. *Torch 2.2.2 in the venv* (quick): `.venv/bin/python -m pip install torch==2.2.2 "numpy<2"`. Result: `make test` 146 passed, 39 skipped, 0 failed. The 39 skipped are the `stream.py train` tests, because the training code needs `torch.amp.GradScaler` (torch 2.3 or newer). `make coverage` then reports 15% (stream.py 49%) and stops at the 25% floor: use `make coverage COV_MIN=0` there.
2. *CPU container with the production torch* (full result: all tests, stream.py 90%, docker/runner.py 100%, whole repo 25%; about 6 minutes on 4 CPUs): from the repo folder
```
docker run --rm --cpus 4 -m 4g -v "$PWD":/src:ro python:3.12-slim sh -c 'cp -r /src /w && cd /w && pip install -q -r requirements-dev.txt numpy torch==2.14.1 --extra-index-url https://download.pytorch.org/whl/cpu && python -m pytest --cov --cov-report=term-missing -q -p no:cacheprovider --cov-fail-under=25'
```

| Command | What it does |
|---|---|
| `make` / `make help` | lists every target |
| `make test` | pytest: `tests/`, plus the script-style `test_*.py` files run as subprocesses (`test_learning.py` and `test_consolidation.py` are left out: they need trained model files) |
| `make coverage` | the same with line coverage: terminal report with missing lines, HTML in `htmlcov/`. Fails below `COV_MIN` (25, the repo-wide figure; raise it as tests are added) |
| `make lint` | `ruff check`, read-only |
| `make ruff` | `ruff check` plus `ruff format --check`, read-only (the pre-commit gate) |
| `make format` | `ruff format`, **writes**. It would rewrite most of the existing scripts: run it only when you mean to reformat |
| `make clean` | removes coverage output and tool caches |
| `make check-dev`, `make check-torch` | say whether the tools or torch can be imported |

The Makefile uses `.venv` when it exists, else `python3` (`python` on Windows). Override with `make test PYTHON=path/to/python`.

**Windows** has no make by default. Install GNU make (`winget install ezwinports.make`, or `choco install make`, or `scoop install make`), then use cmd.exe or PowerShell: no Git Bash needed. Without make, run the commands yourself (`python devtool.py help` lists them):

```
python devtool.py install                       python devtool.py clean
.venv\Scripts\python.exe -m pytest              .venv\Scripts\python.exe -m pytest --cov --cov-report=term-missing --cov-report=html
.venv\Scripts\python.exe -m ruff check .        .venv\Scripts\python.exe -m ruff format --check .
```

Settings are in `pyproject.toml` (ruff `E, F, I, UP, B, SIM, PTH`, line length 250, Python 3.12). Not run on Windows yet.

## What I learned (toy chat set, CPU + Kaggle T4)
- Raw, tokenless audio in works: the net learns tone order, and speech -> short text replies.
- From scratch it sits on a plateau (guessing letters). A curriculum (few short prompts first, add more when the loss is low) fixes it.
- 1024 neurons learn much faster than 256 (44/45 toy prompts in ~1000 iterations).
- Predictive-sound loss, 20 ms steps and up-weighting the first reply letters did NOT help.
- Neuron drift + sleep + rewiring are safe to switch on mid-training (small dip).
- Fast/slow Hebbian plasticity is NOT safe as first written: it collapsed trained models. Bounded rate + bounded trace,
  introduced from zero strength, no longer collapses (small cost); starting it at non-zero strength still hurts.
- Character accuracy under teacher forcing flatters the model; free-running exact-match is the honest metric.

## Comprehension-first training (v6 onward)
- Large models trained only to reply ignore the audio (identical replies for every prompt; "listening gap" = 0). Shuffled-audio
  losses and lower learning rates did not fix it.
- What does create listening: teach recognition WHILE hearing - a streaming CTC head on the free neurons (`train_comp.py`,
  stage A). Unseen sentences (built from known words, never heard) are recognised at ~0.92 character similarity.
- Reading the answer out of the raw network state is the bottleneck (restating a heard sentence: 0.43 sim; with an episodic
  memory over the free-neuron trace + positional keys: 0.53 on unseen, 0.77 on training sentences).
- `--inner` (inner speech): hear -> write out the recognised text -> read it back to itself letter by letter -> answer, with the
  memory attending over the read-back trace. `exam.py` scores prompts that appear in no training set (different numbers/wordings).
- Data: `chat_synth4.py` (worked-out sums etc.), `chat_synth5.py` (+ paraphrases and more tasks); held-out split is by reply text.
- Design rule: input at chat time is ONLY sound (continuous cochlea frames). Typed text is a training aid for the reply side (`--text_seeds`),
  and a word-list snap (`online.load(snap=True)`) exists but is OFF by default (it was worth ~0.01 similarity on the exam).
- Kaggle runs cannot be cancelled: every make_kaggle script carries `timeout` and the trainer has a wall-clock budget + early stop.

## What the overnight experiments showed (Nov 21-22)
- Answering is the bottleneck, not hearing: the net reliably writes out what it heard (0.92 letter similarity on unseen sentences).
- Typed-text training of the reply side (`--text_seeds`, no audio at training time; audio is still the only input at chat time) helped far more
  than spoken-only runs. Text batches are cheap, so tens of thousands of prompts can be used.
- Diagnosed with per-position loss: replies fail at the FIRST letter (all computation must happen before anything is said) and at leaving a
  copy loop. Fixes: replies that think out loud (`chat_synth6.py`: restate the question, count in small steps, give the result) and
  `--echo` (reply = the question as heard + " = " + answer; the question is read with an end marker " =" so the copy pointer also copies
  the marker; only the part after "=" is shown to the user).
- Learning-speed tests (diag): lr 4e-3..8e-3 learns ~40% faster than 1.5e-3; noise on the previous letters / question text (0.05+) slows
  learning a lot; without the memory/copy paths learning is far slower. Training-time mastery tracking per task (`--curriculum`).
- Kaggle: `python -m kaggle kernels delete <owner>/<slug> -y` removes (and so stops) a kernel.

## Run
```
python build_data.py --backend sapi --toy --out data_toy.pt --wavs wav_toy        # Windows voices
python train_chat.py data_toy.pt --iters 1500 --static --curriculum --n 256 --bs 16
```
Kaggle: `python make_kaggle.py <owner> "<train args>" --synth <slug>` then `python -m kaggle kernels push -p kaggle_kernel_<slug>`.

## Wider networks (n=640 and n=1024) did not help

Trained from scratch with the same recipe (echo format, inner speech, copy path, text-only reply training, mastery curriculum, patience stop).
Scored on the 92-prompt spoken exam (answers never in any training set):

| model | in-training unseen reply sim | exam exact | exam sim |
|---|---|---|---|
| q1_final (n=512, PC) | - | 0/92 | 0.50 |
| w640 best (stopped on plateau, 424 min) | 0.64 | 0/92 | 0.38 |
| w1024b best (laptop GPU, run died at ~425 min) | 0.57 | 0/92 | 0.35 |

More neurons fit the text-trained prompts better but generalise worse to spoken, unseen prompts (answers loop and repeat). Capacity is not the bottleneck;
the 512 models remain the best.  Keep `ctm_cur.pt` as the chat model.

## Where the exam loss comes from, and beam search (tested, no gain)

`q1_final` on the exam: spoken 0.50 sim; with the *correct typed text* given as the heard sentence (`exam.py --text`) only 0.52. So hearing is not
the limit - the reading/answering part is (slips in the restated question, wrong worked steps, repeating loops).
Beam search (`CTM_BEAM=6 python exam.py ...`, `CTM_ALPHA` length term; `ctm.generate_beam`) did not help: text input 0.46 (3 exact), with length
normalisation 0.40, spoken 0.40, versus greedy 0.52 / 0.50.  Greedy stays the default.
The in-training "UNSEEN" similarity (0.6+) is optimistic: those prompts share operand combinations with training prompts; the exam is the honest number.

## More fine-tuning variants (all ~0.50; nothing beats q1_final)

| variant | exam sim |
|---|---|
| anneal from q1_final (lr decays to 5 %, laptop) | 0.49 |
| anneal from lap_g2_final (PC) | 0.49 |
| wording variety (`chat_synth7`, ~20 lead-ins/tails, same replies), 82 min | 0.47 |
| arithmetic as its own skill (`--num_w`, number head on the state after reading the question; 1 in 6 operand combos never trained) | head stayed at chance (held-out 0.04-0.09, trained 0.08-0.12; num-ce 2.8 vs chance 3.0) and the reply loss rose from 0.05 to 1.6 - stopped after 52 min |

Typed-text check (`exam.py --text`) shows only 6/92 final answers right: the models memorise whole prompts rather than doing the task.  The skill head failed because the
state has only ~2 settling steps after the last letter, so there is no time to compute; a skill needs thinking time (silent steps) and a number representation.

## Silent thinking steps (`--think N`): no measurable gain

N silent steps (no input, no letters) between reading the question and answering; generic, nothing task-specific.  Fine-tuned from q1_final:
think=16 (PC, 100 min): exam sim 0.52, 0 exact, final word right 8/92 (typed-text check; q1_final 6/92).  think=48 (laptop, 110 min): 0.49, 1 exact.
Within noise of q1_final (0.50).  Every variant tried this far (wider net, anneal, wording variety, arithmetic head, thinking steps, beam search) lands at 0.47-0.52.

## New voice (Piper) and wider practice (2026-11-24)
One realistic neural voice (Piper en_US-lessac-medium; `gen_piper.py`, backend `piper`).  Hearing relearned from 1.3k -> 4.5k -> 13k sentences: 0.65 -> 0.82 -> 0.93 (4.5k) -> 0.87 (13k, with 600 words).
Answers: echo format on the new voice failed (exam_piper 0.32, loops); no-echo + 32 silent thinking steps + `--text_tail` is better.  Wider practice (chat_synth10/11: greetings, feelings, names,
animals, colours, capitals, opposites, calendar, word games, kinds, number skills) raised the 70-prompt spoken selection test (`select_model.py`) from 0.25 (ph5) to 0.33 (w12); more polish (w13) 0.32.
Final: `ctm_final.pt` (= w12), see CHAT_ME.md.  Still not a usable general chat model.

## Closed world (300 exchanges, short replies) after the alignment fix - 2026-11-25/26
`closed_eval.py`: exact free-running reply from the spoken prompt (Piper voice), out of 300 per speed.
| model | normal | slow | fast | chat_check (10) |
|---|---|---|---|---|
| hc8 (first aligned run) | 136 | 132 | 60 | 5 |
| hc11 (all speeds, laptop) = ctm_final.pt | 148 | 138 | 116 | 5 |
| hc12 (hc11 continued, PC) | 158 | 149 | 120 | 3 |
| word codes, fair test from hc11, laptop 90 min: with codes (code_p 0.5) | 155 | 138 | 124 | - |
| same without codes | 154 | 148 | 125 | - |
Word codes (16-bit hash per word on 16 extra inputs during read-back): no gain.  The 16x16 dot-picture input (grid.py --vis_p) is built but not yet tested.
Root bug fixed on 2026-11-25: batches padded each read-back to the longest, so training answered after silent padding steps that real use never has.

## Cellular-automaton core (ca.py, train_chat.py --core ca) - fair trial in progress
Same toy-style recipe (plain sound -> reply, curriculum, 8000 steps) on the 300-exchange world, judged by free-running exact replies:
| core | prompts mastered | char-acc | train exact | held-out (fast speed) exact | time/step |
|---|---|---|---|---|---|
| plain CTM n=1024 (t13, PC CPU) | 260/300 | 0.89 | 0.15 | 0.05 | ~2.5 s |
| CA 12^3 x 8 channels (ca1, laptop GPU) | 150/300 | 0.87 | 0.12 | 0.07 | ~1.5 s |
The CA learns about as well per step as the plain CTM on this recipe (slower curriculum growth, slightly better on the unheard speed).  Next: C=16 (ca2), then S, grid size, lr, inner-speech/hearing aid.

## Growing the world hits a capacity ceiling (n=512)
On the 661-exchange world (chat_synth14) the grown models get ~155 exact at normal speed (PC g14a 153, Kaggle g14 157) - the SAME number of replies hc12 had on the
300-exchange world (158) - and only ~64 of the original 300.  So a 512-neuron model holds roughly 150-160 exact replies; more exchanges dilute rather than add.
Test running: 1024-neuron model from scratch on the 661 world (Kaggle chatctm-w1024, 7 h) - with the alignment fix, width may now help (the old width tests were confounded by the bug).
| hc13 (hc12 polish, lr 5e-4) | 155 | 145 | 125 | 2 |
| hv1 = hc13 recipe + 16x16 dot pictures for numbers (--vis_p 0.5) | 160 | 145 | 121 | 3 |
Dot pictures: +5 at normal speed, -4 fast -> no clear gain (within run-to-run noise).

## Width helps once the alignment bug is gone
| model (661-exchange world) | normal | slow | fast |
|---|---|---|---|
| n=512 (g14a / Kaggle g14) | 153 / 157 | 133 / 170 | 135 / 162 |
| n=1024 from scratch, Kaggle 7 h (kw1024) | 220 | 217 | 190 |
So the ~155-reply ceiling was capacity: 1024 neurons hold ~40% more after 7 h, still rising.
| CA 12^3 x 16 channels (first try) | diverged (init not scaled for 16 channels); fixed init -> too weak, near flat | | | | |
| CA from ca1, all 300 at once, S=6, lr 2e-3 | collapsed (char-acc 0.18 -> 0.09) | | | | |
| CA from ca1, all 300, S=4, lr 1e-3, fast plasticity ON | climbed to 0.48 then collapsed to 0.15 | | | | |
| CA from ca1, all 300, S=4, lr 5e-4, plasticity OFF (ca5) | stable, char-acc 0.75 | | 0.10 | 0.03 | |
Learned plasticity rate went to -0.28 (strongly anti-Hebbian) and is the likely cause of the collapses; plain-recipe CA stays near the plain CTM (~0.1 exact).
Next: CA with the main model's tools (CAInner: hearing head + inner read-back + thinking + aligned batches), then hex vs square layers.
| CA + main-model tools (CAInner: hearing head, inner read-back, 32 think steps, aligned batches), 240 min laptop (cai1) | | | 0.75 | (hearing 0.52) | chat_check 1/10 but fluent words |
With the tools the CA jumps from ~0.1 to 0.75 free-running exact on practised prompts (main CTM hc8: 0.79).  Replies are now real words ('hello', 'i am fine', 'four');
the remaining errors come from weak hearing ('How are you?' heard as 'who').  Next: more hearing practice (cai2), then hex layers with the tools (caihex).
| n=1024 continued on PC 5 h (w1024c) | 254 | 246 | 221 |
| n=1024 continued again on PC (w1024d) | 269 | 267 | 237 |

## Always-on (continuous) models - stream.py / live.py
Free-running on streams of 3 exchanges with random pauses, no teacher; letter-match similarity / exact, normal speed | unheard fast speed:
| model | normal | fast |
|---|---|---|
| CA stream, single-moment letters (st1 v1) | 0.00 (silent) | 0.00 |
| CA stream, letters over S-1 moments + onset decoding (st2) = st_best.pt | 0.68 / 0.17 | 0.28 |
| CA stream + speed stretch 0.25 (st3) | 0.32 | 0.25 |
| CA stream + stretch 0.1, lr 5e-4 (st4, 160 min) | 0.41-0.52 | 0.27-0.33 |
| CTM stream n=512 from hc12 (stc1) | 0.40 / 0.08 | 0.29 |
| CTM stream n=1024 from w1024d (stc2, final best ckpt, 240 min) | 0.51 / 0.13 | 0.24 |
| CA stream + spontaneous firing 0.03 (st5, from st2, 120 min) = st_best.pt | 0.88 / 0.40 | 0.25 |
Spontaneous firing during training HELPED (0.68 -> 0.88 letter match, 17% -> 40% exact at normal speed).
Trial-and-error (no gradients; keep a 1% jitter of connections only if free-running answers improve by >0.01, with a 24-stream guard that rolls back):
v1 without margin/guard drifted DOWN (0.67 -> 0.24: luck on noisy judgements piles up harmful changes).  v2 holds level (PC from st2: ~0.66-0.68 after 890 tries;
laptop from st5: ~0.83-0.86 after 2300 tries) but has not yet improved past its gradient-trained start - the guard keeps rolling back.
Gentle trial-and-error (sigma 0.02, 0.5% of connections, 12 streams, margin 0.01, guard) from st5, 180 min on the PC: guard set 0.860 -> 0.879, but the
fair 30-stream test is unchanged (0.880 / 0.37 exact normal, 0.26 fast vs st5 0.882 / 0.40, 0.25): the gain was fitting its own guard streams.  Continuing (te_pc4).

## Grid dimension (always-on CA, from scratch, spont 0.03, same settings)
| grid | cells | step time (laptop GPU) | after ~3.5 h | free-running normal / fast |
|---|---|---|---|---|
| 4-D 6^4 x 8 | 1,296 | 11.6 s | ~1,000 steps | 0.23 / 0.20 - stopped (user: not worth the time) |
| 3-D 12^3 x 8 (control) | 1,728 | ~3.9 s | ~3,700 steps in 4 h | 0.67 / 0.36 (8% exact normal) |
| 2-D 42x42 x 8 (PC CPU) | 1,764 | ~16 s on CPU | ~1,000 steps in 4 h | still silent; at equal steps (1,000) losses speak 1.6 / hear 2.55 vs 3-D 1.0 / 1.35 -> worse per step |

Verdict of the 4-3-2 comparison: 3-D wins. 4-D learns no faster per step and costs 3x the time; 2-D learns slower per step (signals need ~21 moments to cross the sheet).
| CA 3-D from scratch, spont 0.03 throughout, 8 h (s3d2) = st_best.pt | 0.85 / 0.37 | 0.36 |
Promoted over st5 (0.88 / 0.40, 0.25): -3 points at normal speed, +10 on the unheard fast voice - generalises better.
| s3d2 continued 4 h (s3d3) | 0.86 / 0.30 | 0.36 | (plateau) |
| st5 continued 6 h, lr 3e-4, CPU (st6) = st_best.pt | 0.91 / 0.67 | 0.28 |
Best for live use (normal speed): st6 - 2 of 3 answers exactly right.  Best on an unheard voice: s3d2 (st_general.pt).

## Fresh speech (the real test) - 2026-11-28
Earlier stream scores were measured on the exact training recordings; Piper renders a sentence differently every time and those models answered fresh speech with
nonsense.  New data: every sentence rendered 8 ways (noise scale 0.45-0.95, slight speed change), train on 7, judge on the 8th.
| model | fresh-speech letter match |
|---|---|
| st6 continued on renderings (sr1) | ~0.31-0.36 (plateau) |
| + inner voice (si2) / + slow cells (si3) | ~0.31-0.36 |
| two areas (hearing -> language), language area from scratch / from st6 | silent / 0.19 at 1 h |
| CA 12^3 x 12 channels FROM SCRATCH on the renderings, 8 h Kaggle (kc12) = st_best.pt | 0.71 (17% exact) |
Lesson: start from scratch on varied renderings (a model first trained on one rendering per sentence never unlearns it), and more signals per cell (12) help.
| kc12 continued 4 h on the laptop, lr 5e-4 (c12b) = st_best.pt | 0.81-0.84; stream_check 10/18 exactly right, rest close |
| kc12 grown onto the 661-exchange world, 8 h Kaggle (grow14) = st_big.pt | 0.93 on its own fresh renderings; stream_check 5/18 exact, most close |
| kc12 on 16 renderings, PC CPU (c12r16, mid-run) | 0.82-0.89; stream_check ~7/18 exact |
| kc12 on 16 renderings, PC 9 h (c12r16 final best) | 0.88; stream_check 6/18 exact (i am ctm, seven, even, blue, paris, cold) |
| Kaggle 8 h many-wordings from st_big (wordings) | unseen phrasings 0.47 at the end (laptop 5 h: 0.35, PC: 0.24-0.30); by hand still poor ('capital of Italy?'->'yos') |
Diagnosis (kw15): it HEARS the unseen phrasings well (transcript similarity 0.895: 'i want to know tell me the capital of sweden' -> 'ui want to know tlme thhe
capital o sween'), so the failure is turning a new wording into the right answer, not hearing.  Next idea: the two-area design (hearing area -> letters ->
language area) trained long enough (8 h+), so the language area learns from clean letters like the text-trained models did.

## Predictions vs outcomes (offline night 2026-11-29/30), unseen phrasings
| run | predicted | outcome | verdict |
|---|---|---|---|
| A: CA 16 signals from scratch, laptop ~16 h | 0.45-0.55 | 0.27-0.28 (fits its own phrasings only 0.23-0.26) | wrong (too optimistic): more signals per cell is not the lever; dropped |
| B: st_best on 6 renderings, PC 10 h | 0.35-0.40 | ~0.30 (flat) | slightly lower; confirms renderings/hearing are not the bottleneck |
| C: Kaggle continuation of the 0.47 model | 0.50-0.55 | 0.39-0.43 (trained phrasings 0.56-0.66) | wrong: the single-grid CA has plateaued on new wordings |
Next (decision D, as planned): two-area brain (hearing CA -> letters -> language CA), long run.
| D: two-area (hearing from kw15 -> letters -> language area from scratch), laptop 7.5 h | > 0.43 | unstable 0.00-0.28 (talks, then falls silent) | wrong so far: the language area does not settle |

## Speed (training step, 3 exchanges per stream)
| core | machine | batch 16 | half precision (bf16) | batch 64 |
|---|---|---|---|---|
| CA 12^3 x 12, 5x5x5 bonds | laptop GPU | 5.7 s | 13.7 s (slower!) | 35 s (worse per sample) |
| CA 12^3 x 12 | PC CPU, batch 4 | 29 s | - | - |
| PIPES 8^3 x 12, 6 layers, 3x3x3 pipes (pipes.py) | PC CPU, batch 4 | 16.5 s (1.8x faster) | | |
| PIPES 8^3 x 12, 6 layers, doubling scan | laptop GPU | 11.3 s (2x SLOWER than the CA) | 9.1 s | out of memory |
Pipes are parallel over time but move far more data per step (every layer, every cell, every moment at once) - on this 6 GB GPU that costs more than the
CA's step-by-step loop saves.  Testing cheaper separable pipes + an O(T) log-space scan next.

## Binary grid prototype in Rust (bitca/)
Every cell = 64 on/off signals in one u64; a connection is an AND through 64-bit excite/inhibit masks per neighbour, counted with popcount; a signal fires if
excite - inhibit >= threshold.  Bit-sliced counters + bit-sliced compare + all cores (rayon).  Results identical to the simple version.
12^3 cells x 64 signals (110k neurons), 3x3x3 neighbourhood, PC CPU while another training run uses it fully:
| activity | simple loop | fast |
|---|---|---|
| ~45% of signals on | 7.2 ms / moment | 3.5 ms |
| ~3% on (brain-like sparse) | 1.4 ms | 0.40 ms |
For comparison, the float CA (12^3 x 12 signals) forward pass is ~1 ms per stream-moment on this CPU - the binary grid runs 5x the signals ~2.5x faster.
| CA 12^3 x 12, SEPARABLE bonds, k5 / k3 | laptop GPU | 4.05 s / 3.92 s (1.4x faster than 5.7 s) | | |
| PIPES separable, log scan, time chunk 64 / 32 | laptop GPU | 8.7 s / 6.6 s | | |
| PIPES separable, doubling scan, chunk 64 / 32 | laptop GPU | 11.4 s / 7.4 s | | |
Pipes stay slower than the separable CA (3.9 s): on this 6 GB GPU the parallel scan is limited by moving data, and smaller time chunks (closer to
step-by-step) are faster.  Speed is not the pipes' win here; the open question is whether their long-holding valves answer new wordings better -> training run.

## Parallel-in-time (fixed-point / Jacobi) running of the trained CA - tested, no gain
Guess the whole path, improve every moment at once from the previous moment's guess.  On st_best (256 moments): the difference from step-by-step stays
~40-65 for 80 rounds and only vanishes after all 256 rounds (56 s vs 4.7 s step-by-step).  The trained grid does not "forget fast" - its dynamics are
not contracting (it keeps information, even amplifies it), so errors in the guess travel all the way down the time line.  Newton-type versions converge
faster in theory but need the grid's full Jacobian (too big here).
Timing breakdown per training step (laptop GPU, batch 16): batch building and losses ~0.01 s each - all the time is the brain, mostly its backward pass.
| core | forward | backward+update | total |
|---|---|---|---|
| CA separable k3 | 0.8-1.0 s | 2.3-2.8 s | 3.4 s |
| pipes, autograd scan | 1.0-1.3 s | 4.5-5.5 s | 6.1 s |
| pipes, hand-written reverse scan (LinScan, gradcheck exact) | 1.1-1.2 s | 3.4-4.0 s | 4.7 s |

## Pipes / valves, second round (2026-12-01): a wiring bug, then a real result
**Bug (runs 400, 407, 410 invalid):** flow moves one cell per pipe layer; with G=8, 6 layers of size-3 pipes the mouth on face z=7 could never receive the ear's face z=0 (mouth sensitivity to sound measured exactly 0.0; speak-ce stuck 1.2-1.4, silent for 7 h). Fix: `--pipe_mouth mean` (mouth reads the top layer averaged over depth); `face` mode now refuses layouts the ear cannot reach.

**Speed (laptop GPU, bs 16, G8 C12 L6 k3 sep, ckpt):**
| variant | s per step |
|---|---|
| log-space scan | 4.7 |
| blocked cumprod scan (block 16) | 3.14 |
| cumprod + bf16 autocast | **2.5-2.6** (faster than the separable CA 3.4) |
| chunk 64 instead of 32 | 3.15 (no change) |
| depthwise pipes as 27 shifted multiply-adds (own backward) | ~11 (worse) |
| 'axes' pipes (3 x 3 taps, own backward) | ~5 (worse) |
cuDNN's grouped conv is fine on this GPU; the replacements lose. (The `--prof` flag profiles a bench step - its own step is slow, ignore the BENCH average when it is on.)
**Bigger net:** G10 C12 L8 bs16 chunk16 = 28-43 s per step (GPU memory 5.9 of 6.1 GB, spills): the memory limit, not arithmetic, caps the size. Next: bs 8.

**Quality (run 411: pipes G8 C12 L6, mouth=mean, cumprod + bf16, 7 h, many-wordings data p15r, test = 80 unseen phrasings):**
silent until step ~800 (35 min), then speaks; steps 5-9k: unseen-phrasing letter-match 0.35-0.54 (12 samples per eval, noisy), exact up to 25%, speak-ce 0.06.
Fresh hand-typed speech (stream_check, pilot/pipes4_final.pt vs the grid's best unseen-wording model pilot/kw15_best.pt):
| prompt | pipes | grid kw15 |
|---|---|---|
| hello | hello to you too | helo te  e da |
| what is your name | hello to you too | i am k acl rnre gnty nlkl t waks |
| what is two plus two | fourteen | fteivete |
| how are you today | hello to you too | mimrahd m |
| say the word four | four | tyheha |
| good morning | good day to help | g aed m n m |
| are you a robot | b a d | h a om   ya y |
| what day comes after monday | du | msuuday |
Pipes: 3 clean, 5 wrong; grid: 0 clean (mostly garbled letters). Caveats: different training budgets; pipes net is 8x8x8x12 (6k values) vs the grid's 12x12x12x12 (21k).
So the valves work and are at least level with the grid on unseen wordings. They are NOT dropped.

## Binary brain (bitca), second round
learn1 (fixed guard streams): overfit, held-out 0.185 -> 0.154. learn2 (fresh paired judging): 39% of flips accepted = noise. learn3 (two independent fresh sets): 18% accepted, flat 0.164.
learn4 (latching binary valves, LATCH signals hold until >=2^LRES inhibitory inputs): too many latches (16-32) silence it; 8 latches gave baseline 0.208 on 12 streams = noise; flat.
**Finding:** the perceptron readout was the bottleneck. learn5: 8 passes + letter mistakes count x3 -> untrained brain 0.164/0.185 -> 0.288/0.241 (trained / held-out). Reading more layers does not help (3 layers: 0.25/0.20; 6: 0.11; with the ear layer: silent). Random flips on top: flat (0.251 -> 0.231 after 260 tries).

## Inside the pipes brain (2026-12-01): do regions form?  (look_inside.py, look_inside.png)
Activity while LISTENING / SPEAKING / IDLE per cell, pipes4_final on unseen phrasings.  Mild regions near the ear (z=0-2, layers 0-1; neighbour correlation 0.4 vs 0 shuffled), mostly forced by the wiring (flow moves one cell per layer); deeper layers only weakly clustered (0.10-0.14).  Listening and speaking use largely the SAME cells (overlap correlation 0.4-0.5): no separate hearing and speaking sectors; the mouth reads all depths, so there is no output location either.  Upper layers are near saturation everywhere (|tanh h| 0.7-0.9).
Test-time spontaneous firing (24 unseen streams, same seed): 0 -> 0.41, 0.01/0.03 -> 0.46, 0.1 -> 0.38, 0.3 -> 0.42: the training level (0.03) is already right.
