# ChatCTM compared with the human brain

The idea (the user's, 2026-12-10): evolution has already spent millions of years on brain design, so copy it instead of inventing.
A check runs every 12 hours: *What is the difference between the design and the human brain? How can it be made closer (and therefore probably better)?*
Newest section last. The list of experiments is at the end.

---

## Check 1 - 2026-12-10 evening (model nTr5)

### What the model is made of
| Part | Share of the 8.5 M weights | Nearest brain part |
|---|---|---|
| Speech area (GRU, 1024) | 43% | Broca's area + motor cortex |
| Hearing area (GRU 2x384) | 22% | auditory cortex / Wernicke's area |
| Listening memory (attention) | 19% | the "phonological loop" of working memory |
| Training-only aids and output layers | ~15% | - |
| **The 3D grid (pipes and valves)** | **0.5%** (1% with its ear) | the sheet of cortex itself |

**Measured (evalout/ablate_grid.py, 80 never-practised questions each):** whole model 99% colour / 85% who-has; with the grid's layers switched off 0% / 0% (it says nothing at all).
So the grid is tiny but everything goes through it. (This shows this trained model depends on it, not that a grid beats another design.)

### The differences

1. **Loops between neurons.** Brain: cortex is full of loops; higher areas send as much back down as comes up, so activity can keep itself going.
   Ours: inside the grid, signals only travel upward within one moment; a cell remembers only *itself* (pipes.py:302, `h = a * hs[li] + b`). No cell ever hears from a cell above it.
   This also falls short of the user's own rule "free recurrence". Spontaneous noise (pipes.py:224) just fades away, because there is no loop to carry it.
   *Likely to help: yes (thinking before answering, holding a thought). Cost: high - the parallel-over-time speed trick and the GPU kernels assume no such loop; try feedback delayed by a whole chunk first.*

2. **Learning by predicting.** Brain: learns mostly with no teacher, by guessing what it is about to sense and correcting itself; a baby hears speech for about a year before saying words.
   Auditory cortex has measurable predictive activity for speech, and a model that learns only by predicting the next bit of speech can find word boundaries (Rohrlich & O'Reilly, arXiv 2108.06065).
   Ours: learned only from lessons with the right answer written down (stream.py:1028).
   *Likely to help: yes, aimed squarely at the weakest skill (unfamiliar words = a hearing problem). Cost: low.* -> **Experiment 1, running.**

3. **Memory that lasts.** Brain: the hippocampus stores something heard once and keeps it; sleep replays it into long-term memory.
   Ours: the listening memory is wiped each time the model speaks (listen_mem.py:99 only looks at the current turn). Say your name, get an answer, ask again: it is gone.
   *Likely to help: very visibly. Cost: medium - let the memory reach earlier turns, and write practice conversations that need it.* -> next in line.

4. **Learning while in use, and sleep.** Brain: synapses change while you use them, driven by reward and surprise.
   Ours: weights are frozen while you chat (chat_fast.py:128, `torch.no_grad()`). The user's trial-and-error idea exists (stream.py `perturb`) but is not used.
   This is the user's rule "neurons change during use and in sleep big changes stay", currently not met.
   *Likely to help: yes if done as "correct it and it remembers"; random jitter alone was far too slow. Cost: medium.*

5. **Learning rule.** Brain: each synapse changes from what happens locally. Ours: backpropagation through everything.
   *Not worth copying: backpropagation is stronger than any known local rule on a GPU.*

6. **Spikes.** Brain: neurons send sparse pulses, mostly to save energy. Ours: smooth numbers. *Not worth copying: slower on a GPU (the binary version was already dropped).*

7. **Excitatory and inhibitory cells.** Brain: about 80/20, each cell only one or the other. Ours: any connection can be either. *Unclear benefit; low priority.* The valves already do the damping.

8. **Hearing itself.** Brain: speaks sound and hears it, which is how babbling teaches speech. Ours: outputs letters and is fed its own letters back. Text out is the user's design; a practice mode that speaks and re-hears is possible later.

9. **Same wiring everywhere.** The grid uses one set of connection weights at every place (pipes.py:150), which is why it is so small. Cortex repeats a circuit, but every synapse has its own strength.
   *Worth testing: more channels or per-place weights (the user wants a bigger net). Cost: speed.*

10. **Size.** Brain: about 86 billion neurons and roughly 100 trillion synapses. Ours: 8.5 million weights. Not closable on this laptop.

### Order of work
1. Next-sound prediction (cheap, running).
2. Memory across turns (hippocampus).
3. Feedback loops in the grid.
4. Learning from correction while chatting, consolidated in "sleep".

---

## Check 2 - 2026-12-11 morning (focus: memory)

### Verdict on experiment 1 (next-sound prediction): not proven, not adopted
Two complete rounds: unfamiliar words better (farcol .12/.08, farwho .15/.12, say .37/.32; farme even .155/.16), familiar tasks slightly worse (yes-no .83/.87, ordinary .88/.90).
Questioning last check's "likely to help: yes": the evidence is weaker than expected. Also found today: 222 of the 300 "never practised" test words had been practised alone in data_und_words, so those scores never measured truly new words.
Round 3 is finishing; Kaggle's hearing-only runs (base vs predict, with every test word removed from practice) will answer it more cleanly this afternoon.

### Memory, gone into properly
The theory with the best support (complementary learning systems; [Kumaran, Hassabis & McClelland 2016](https://web.stanford.edu/~jlmcc/papers/KumaranHassabisMcClelland16FinalMS.pdf), [Schapiro et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC5124075)): two systems.
The **hippocampus** learns fast, from one hearing, keeping each experience distinct. The **cortex** learns slowly; during sleep the hippocampus replays experiences to it, mixed together, so new things settle in without wiping old ones.

| Brain | Ours before today | Worth copying? |
|---|---|---|
| Working memory: activity holds a few things for seconds | grid valves hold about a second; the speech area's state | have it, weakly |
| Hippocampus: something heard once can be recalled later | nothing: the listening memory only sees the current turn (listen_mem.py:106) | **yes - built today** |
| Memories are kept distinct (sparse codes) so two similar ones do not blur | dense numbers | later, if two stored facts get confused |
| Sleep replays the day into long-term memory | weights never change in use (chat_fast.py, `torch.no_grad()`) | yes, natural next step: replay what the memory stored, as overnight practice. This is the user's rule "in sleep big changes stay" |
| Forgets by relevance | ring buffer drops the oldest | not yet |

**Checked by trying it, not by reading code** (nTr5): after "the ball is green" / "Anna has a cat" / "I like apples" and its reply, asking about each got unrelated answers.

### Built: recall memory (`--recall_mem`)
A second store beside the listening memory (listen_mem.py:136) that keeps what was heard in EARLIER turns. It stores only moments with sound (about 10 s of speech), so silence does not push things out, and the speech area learns to look into it (with the same kind of "look here" training aid that made the first memory work).
Practice: data_recall.pt, 4000 two-turn conversations ("my name is june." -> "okay" ... "what is my name?" -> "your name is june"); test: data_recall_test.pt, 150 with word pairings never practised.
Checked: training and live computation agree to 3e-7; without the store an earlier sentence has exactly zero effect.

## Check 3 - 2026-12-11 evening (focus: speed of finding out what works; the check is now hourly)

User: not happy with the speed. Where the time goes:
- The laptop does ONE 150-minute run at a time, GPU only ~55% busy and heat-throttled (clock 2370 of 3105 MHz, throttle reason "software thermal"), so a pair (treatment + control) takes 5 hours and every single comparison is within noise (+-.03).
- Kaggle's two T4s and its 30 GPU hours a week were idle (quota 0.00/30 h), because only the hearing-only job fitted a T4.
- Test leak on the laptop side (222/300 far words practised) makes far-word comparisons unfair.

Results judged this hour
- Next-sound prediction: hearing-only on Kaggle (far words excluded from practice): no effect on the already trained 2x384 hearing; essential for a FRESH bigger 3x640 area (far-colour words exact .225 vs .135; unpredicted big one failed completely, .013).
- Bigger hearing area inside the whole model (04e vs 04d, one round): hear-ctc .153 vs .202, task scores equal (chat .902/.896, yn .892/.833, farcol .053/.080, farwho .153/.180, farme .110/.180; 23% fewer steps). Better ears did not move the tests: the limit is further in (and the far tests are leaky). Keep, not yet proven useful.
- Recall memory after round 1 (04c vs 04d): RECALL .080/.053 exact (noise). Diagnostic evalout/recall_diag.py on nRm1: where it LOOKS is already right: 60% of attention within 4 moments of the right letter's place in the told sentence (peak 4 moments away, chance 20). So retrieval works; turning what it finds into spelled letters is what is still weak. Wait for rounds 2-3 (05c/d, 06c/d).

Speed change started: run the actual experiments on Kaggle too.  `make_kaggle_full.py` builds a kernel that runs the laptop's own stream.py jobs on both T4s side by side (no fast kernels, fp16): pilot `full-pilot` (12 minutes, memory vs no-memory from nRm1/nRp1) measures steps per second.  If a T4 manages at least ~1/3 of the laptop's speed, two extra arms run all the time next to the laptop.

## Check 4 - 2026-12-12 11:00 (focus: retrieval control)

Result: the recall memory works and grows each round (RECALL exact .080/.153/.220/.273; control .053/.067/.060).  Its cost: ordinary tasks a little worse (chat ~.87 vs ~.91, maths ~.76 vs ~.80).
Brain: retrieval is not automatic; the prefrontal cortex controls when the hippocampus is used and can stop retrieval (Anderson's retrieval-stopping work, https://pmc.ncbi.nlm.nih.gov/articles/PMC5106245 ; pathways still debated, https://pmc.ncbi.nlm.nih.gov/articles/PMC3354918 ; search excerpts only, full texts not read).
Ours: once anything was said earlier, the speech area HAD to read something from it at every moment (listen_mem.py: the empty slot is allowed only when nothing older exists).  Likely (not proven) cause of the cost.
Built: --recall_gate, a learned gate from the speech state on the recalled signal (starts 98% open; "neurons dampen signals").  Tested: training = live (3e-7); shut gate = no memory at all; added to a trained model it changes outputs by at most .004.
Queued: 450611_10g..13g (from nRm6, 15% practice, gate) against 10c..13c (same, no gate) and 10e..13e (30% practice).

## Check 5 - 2026-12-12 12:15 (focus: speed - idle compute)

No laptop run finished since check 4.  Kaggle had 29.7 of 30 GPU hours unused.
Put the retrieval-gate question on Kaggle too: kernel YOUR_KAGGLE_USER/full-gate, both arms at once on 2xT4 (gate vs no gate, warm start nRm4, 300 min each; T4 is about a quarter of the laptop, so ~13k steps each).  Queued at Kaggle since 12:10; still waiting for a machine at 12:16.
Miniature (reward learning): floor (no reward) .04 name letters, own-signal reward .13 (400 steps), still rising with more steps (B_self1200 running).  The earlier "repeat" was the same seed, so it was NOT a repeat; added --seed and started a real one, plus a 1200-step perfect-checker run for comparison.

## Check 6 - 2026-12-12 13:10 (focus: what dopamine actually carries)

No laptop run finished.  Kaggle full-gate still queued (1 h).
Miniature finished runs, name letters right after trial and error (chance about .04): no reward .04; own-signal .13 / .10 (400 steps), .18 (1200); perfect checker .05 (400), .28 (1200).
Brain: in singing birds, dopamine neurons do not report reward, they report whether this syllable went better or worse than recent practice of THE SAME syllable (Gadagkar et al. 2016, https://pmc.ncbi.nlm.nih.gov/articles/PMC5464363 ; search summary only).
Ours compared each letter with the average over all different names at that position: not "this syllable".
Built: `dopamine_mini.py --tries K` - K attempts at the same conversation, each compared with the other K-1 (same compute, fewer different conversations; taught part unchanged).
Running (/tmp/iso10, 400 steps): tries=4 oracle and own-signal, two seeds each, plus the missing tries=1 oracle seed 1.

## Check 7 - 2026-12-12 14:10 (focus: speed - drop settled controls)

08c_memory done: RECALL exact .287 (round 5; rounds 1-4 .080/.153/.220/.273; no-memory controls stayed .053-.067).  Ordinary tasks against the last control 07d: chat .896/.860, yn .858/.850, who .900/.895, maths .745/.762, pick .408/.450, never-practised words .074/.148.  The cost has mostly gone except maths, pick and new words (single runs).
Recall growth is flattening (.273 -> .287).  Live typed test of nRm5: 0 of 4 right (nRm4: 1 of 4), so CHAT_ME still points to nRm4.
Speed: the question "does the recall memory help" is settled, so dropped the no-memory control 09d; started the gate comparison from the newest model: 09c (nRm5) vs 09cg (nRm5 + gate), answer about 21:15 instead of 23:46.

## Check 8 - 2026-12-12 15:30 (focus: speed - answers from one run)

No laptop run finished.  Speed problem: the recall test had 150 cases, so a difference of a few points could not be seen.
Built: evalout/build_recall_big.py (data_recall_testbig.pt: 900 cases, 150 per question kind, 297 different conversations) and evalout/score_recall.py (scores saved models on this PC's CPU, ~3 min per model, paired difference with error bar).  It reads higher than the laptop's GPU test (nRm5 .327 vs .287 on the same 150), so compare only within it.
First use (on a first, unevenly mixed version of the big test; the per-kind numbers are unaffected by the mix), memory nRm5 vs no-memory nRp4:
  colour of MY thing .65 / .00 | colour of THE thing .47 / .00 | what I have .36 / .09 | what I like .99 / .51 | MY NAME .17 / .08 | WHO HAS IT .11 / .07
So the memory works well when the answer is one of a few familiar words and poorly when it is a name.  Next: more practice with names (and check where recall looks on name questions).

## Check 9 - 2026-12-12 16:20 (focus: why names fail; brain idea: recall = replaying the old sound into working memory)

Round 5 control done (08d): RECALL .080 (memory .287).  Cost of memory this round: maths .745/.777, say-a-word .294/.394, never-practised words .074/.185 (single runs); chat .896/.840, yes/no, who fine.
Idea tested on PC (evalout/score_joined.py): the brain re-creates the stored sound pattern on recall, so maybe putting the old sound before the question (one utterance) lets the good within-turn reader answer.  NOT TRUE for this model: joined .24 overall, names .04 (across turns with recall memory: .48 overall, names .20).  Caveat: the joined audio switches voice settings in the middle.
Second guess tested: names fail because most were rarely practised.  NOT TRUE: the 12 much-practised names .15, the other 56 names .14.
What is left (big test, nRm5): food .99-1.00, colours .57-.63, animals .41, names .09-.20: accuracy falls as the number of possible answers grows, so recall seems to carry a coarse clue more than the sound itself.  Untested.  Candidate next change: a wider recall reader (several heads, the within-turn reader's trained keys/values).

## Check 10 - 2026-12-12 17:15 (focus: does recall look in the wrong place, or bring back too little?)

No laptop run finished.  Diagnostic evalout/recall_oracle.py (nRm5, 200 cases, teacher-forced; at the recalled word's letters the attention is forced onto the estimated spot where that letter was heard):
  name letters right: own look .67 | forced look .65 | recall off .44      (whole name .19 | .12 | .00)
  colours, whole word: own .61 | forced .37 | off .01        animals: .38 | .25 | .09        food: 1.00 | .78 | .11
So forcing the right place does not help, it hurts: the model does not read the word out letter by letter from that spot; it has learned to take something broader.  Limits: the spot is only estimated (evenly spaced letters), and a forced look is unlike anything it practised.
Reading: the next thing to try is a richer recall read-out (several heads, starting from the within-turn reader's trained weights), not a better pointer.

## Check 11 - 2026-12-12 18:15 (focus: build - recall re-uses the original representation)

No laptop run finished.  Built --recall_wide (listen_mem.py): a second recall reader with 4 heads that reads earlier turns through the SAME trained keys and values the within-turn memory uses, with its own query (starts as a copy) and a zero output, so at first nothing changes.  Idea: remembering re-activates the original representation instead of a separate thin copy.
Tested: identical to the model without it until trained; training = live (4e-7); turn-1 content reaches turn 3 through it; gradients flow; short training run saves and reloads.
Queued: 450611_09cw_memory_wide (from nRm5, after the gate run) against 09c_memory (same start and settings).  One round is a first look, not a verdict: the new reader starts from nothing.

## Check 12 - 2026-12-12 19:20 (focus: round 6; sleep and replay)

Round 6 (09c, nRm6): laptop RECALL .300 (rounds 1-5: .080/.153/.220/.273/.287); big PC test .459 vs nRm5 .480 (-.021 +- .019, noise).  So recall has stopped growing.
Ordinary tasks came out WORSE than round 5: chat .823/.896, maths .677/.745, yes/no .792/.858, never-practised words .000/.074.  But this run got 18k training steps instead of 26-28k: the laptop has been 1.6x slower since about 16:00 (0.50 s/step; GPU and CPU near 90 C; cause not established, heat likely).  Not a clean comparison with round 5.  09cg (gate) runs at the same slow rate, so gate vs 09c stays fair; CHAT_ME stays on nRm4.
Brain (replay): in people, hippocampal replay during quiet REST favours what was learned weakly, and predicts later improvement when sleep follows (Schapiro et al. 2018, https://pmc.ncbi.nlm.nih.gov/articles/PMC6156217 ; search summary only; not measured during sleep itself).
Ours practises every task at a fixed share, however well it already does.  Idea (not built): after each run, give the tasks it scored worst a larger share in the next one.  Caveat: more practice did not help names (check 9), so it may only help some skills.

## Check 13 - 2026-12-12 20:10 (focus: speed - the laptop, and a second machine)

No run finished.  Cause of the slowdown narrowed: laptop CPU (Clevo, no battery detected) held at 200 MHz (max 5200): a plain 20M-addition loop takes 20 s; its thermal limit is set to 87 C and the package reads 88-89 C.  Heat or firmware power protection; not fixable without the user (no root).
Used Kaggle as the second machine: kernel full-wide (arms: memory vs wide reader, both from nRm5, 300 min, 2xT4).  Both full-gate and full-wide running.

## Check 14 - 2026-12-12 20:55 (correction: Kaggle full-model runs never learned)

Kaggle full-gate finished; gate and no-gate scored identically because NEITHER model learned: weights moved 0.0004% (laptop rounds: 5-15%).  Cause (measured, kernel amp-debug): in half precision (--amp16) on the T4 every one of 114 gradient tensors is NaN, and the scaler silently skips the step.  Full precision: finite gradients, 1.7 vs 1.4 s/step.
So INVALID: Kaggle full-pilot, full-gate, full-wide (the gate / wide questions are NOT answered by them).  Hearing-only Kaggle runs are a different script and did learn.
Fixed: make_kaggle_full.py removes --amp16; stream.py now counts skipped steps and stops if most are skipped.  Rerun: kernel full-wide2 (memory vs wide, from nRm5, 330 min, full precision).  Gate: the laptop run 09cg (bf16, learns normally) is the only valid test.

## Check 15 - 2026-12-12 21:15 (focus: never again train without learning)

No run finished (09cg ends ~21:20).  Built: every run now ends with "LEARNED: the saved weights differ from the start by X%" and a loud warning below 0.2% (laptop rounds move 5-15% on the tensors checked; the broken Kaggle runs 0.0004%).  Tested with a short run (6 steps: 0.01%, warns, as it should).  Installed on the laptop.
Checked: the hearing-only Kaggle runs used full precision, so their results stand.

## Check 16 - 2026-12-12 22:00 (gate result; long conversations)

GATE WORKS (laptop, same start nRm5, ~18k steps each): RECALL .413 (gate, 09cg) vs .300 (09c); big PC test .521 vs .461 (+.060 +- .019); colours .67/.45 (the) and .77/.69 (my); ordinary tasks equal or slightly better.  One run per arm: replicate queued (10c vs 10d, from nRm6).  (The Kaggle gate test was void, see check 14.)
Live finding: one fact then the question = 5 of 6 right; the same facts in ONE long chat = about 1 of 6.  Training never had more than one fact stored.  Measured (score_multi.py, 900 cases, two facts then the question): nRm6 .318 and nRg1 .318 (one fact: .46/.52); asked fact told first .41, told last .22.
Brain: the hippocampus keeps MANY episodes apart and the cue picks one.  Built --recall_multi (two facts told before the question); queued 10a_gate_multi vs 10b_gate (both from nRg1).  Test: evalout/score_multi.py.

## Check 17 - 2026-12-13 05:30 (wider recall WORKS; two facts; surprise; a clock fault)

WIDE RECALL (--recall_wide, several-head reader through the within-turn keys/values) is the biggest memory gain so far:
laptop RECALL .567 (09cw) vs .300 (09c, same start) and .413 (gate); big PC test .658 vs .467 (+.191 +- .025; gate .521); names .50/.35 (much/rarely practised) vs .20/.16; two facts .426 vs .319.
Kaggle full-wide2 (fp32, weights moved 3%): .513 vs .353.  One caveat: there chat .76 vs .86; on the laptop chat did not drop (.867 vs .823).  KEEP.
TWO-FACT PRACTICE (10a, gate, 60%): two facts .379 vs .319 at the start point, order bias gone (.365/.393), but ONE fact .436 vs .521.  Its control 10b was spoiled (below) -> undecided.  Clean tests: laptop 11c vs 11d, Kaggle full-multi (wide vs wide + multi .5 from nRw1).
AROUSAL / SURPRISE (miniature arousal_mini.py, one seed, 500 steps): surprise weights shared out around 1: .715 vs control .725 = no gain.  As stream.py --surprise_w writes it (average below 1 while error falls): .29 = much worse.  DROP; do not use --surprise_w.
CLOCK FAULT: the laptop's hardware clock is in local time, so after a reboot it runs 7 h ahead until the network sync; the sync during 10b made the clock jump back and the run thinks it has 7 extra hours (ends ~12:00, learning-rate schedule wrong).  stream.py now times runs with time.monotonic() (installed; backup ~/ctm/held/code_before_monotonic).

## Check 18 - 2026-12-13 06:15 (focus: hippocampal index - keeping episodes apart)

Brain: the hippocampus stores an INDEX of the whole event; one cue ("cup") brings back all of it (Teyler & DiScenna's indexing theory; Horner et al. 2015, holistic recollection, https://link.springer.com/article/10.1038/ncomms8462 ).
Ours: recall attends to single moments of sound (content + position in its sentence).  Nothing says which SENTENCE a moment came from, so with two facts the answer's word cannot be tied to the cue's word (especially when the wanted word comes BEFORE the cue: "anna has the cat").
Built episode_mini.py (two facts, one asked; key-first and value-first): arm 'frame' = as now, arm 'episode' = each moment also findable by the strongest features of its whole sentence.  900 steps, seed 0: frame .585, episode .625 (n=200, one seed: within noise; both near the .5 of guessing which fact).  Now 1500 steps with swap counts, plus arm 'cue' (the question's own sentence pattern calls up the matching one).  If it wins: port to listen_mem.py (training: per-turn max over the time line; live: per-turn index in the store).

## Check 19 - 2026-12-13 07:25 (SENTENCE CUE works in the miniature; built into the model)

episode_mini.py, 1500 steps, two facts then a question, unseen words (n=200, seed 0): memory as now .735 (answered with the OTHER fact 13%) | sentences tagged, speaker asks .71 (14%) | SENTENCE CUE - the question's own sentence pattern calls up the matching stored one - **.98 (0%)**.  Second seed running.
So the missing piece was pattern completion: the cue itself retrieving the episode, not the speech area having to work out what to ask.
In the model: --recall_episode (listen_mem.py; cfg pipe_episode): per-sentence pattern = strongest features over its sounds; bias added to both recall readers and the looking aid.  Zero at start (identical to before), learns 5x faster.  Tests: new-and-unused difference 0, training vs live 3e-7, short run + reload fine (evalout/test_episode.py, smoke_episode.py).  Installed on the laptop (backup ~/ctm/held/code_before_episode).
Running against controls: Kaggle full-episode (cue nKe6 vs control nKv6, both wide + two-fact practice, from nRw1, 300 min); laptop 11d (nRe2) vs 11c (nRx2).  Score with score_multi.py AND score_recall.py.

## Check 20 - 2026-12-13 08:10 (correction: the sentence cue did not repeat)

Seed 1 of the miniature: cue .705 vs frame .740 (seed 0: .98 vs .735).  In seed 0 the cue arm took off between steps 450 and 750; in seed 1 it followed the frame curve.  So the learned (random-start) sentence match is a lottery: NOT established.  The model build (--recall_episode) has the same learned match (zero start), so treat its comparisons as open.
Trying arm 'match': the overlap of the two sentence patterns is built in (CA3 overlap after dentate-gyrus-like removal of what all sentences share), only its strength learned.  Seeds 0,1,2 running.  If it takes off on all three, add it to listen_mem.py before the laptop's 11d starts (~17:00).

## Check 21 - 2026-12-13 08:45 (BUILT-IN sentence matching works on three seeds; in the model)

episode_mini.py arm 'match' (overlap of the sentence heard last with each stored sentence, after removing what all sentences share; only the strength is learned): seeds 0,1,2 = 1.00 / 1.00 / 1.00 by step 832 (at 624: .985 .99 .945), wrong-fact answers 0.  Final at 1250 steps: 1.00 / 1.00 / .99.  Memory as now at 1250 steps: .735, .74.  Learned matching: .98, .705.
Brain: overlap between stored patterns is wiring (CA3 recurrence after dentate-gyrus separation), not something learned by trial.
In the model: --recall_match (cfg pipe_episode = 2), starting strength 3, learns 5x faster.  Tests: training vs live 3e-7; with ONE stored sentence it behaves like before (2e-7); short run + reload fine.  Installed on the laptop (backup ~/ctm/held/code_before_match).
Running against controls: Kaggle full-match (nKf6 vs nKw7) and full-episode (learned version, nKe6 vs nKv6); laptop 11d (nRf2) vs 11c (nRx2).  Limits: the miniature has six topic words and clean sound; the full model has not shown the gain yet.

## Check 22 - 2026-12-13 09:18 (new test: LONG CHAT)

evalout/score_long.py: four facts told, one asked (450 cases).  nRg1 .249, nRw1 .269 (+.020 +- .023): the wide reader's gain is gone with four facts.  By place of the asked fact: said first .41, later ones .16-.25.  This is the failure the user meets in a typed chat; training never held more than two facts.
Use it, with score_multi.py, to judge the sentence-matching runs.  If matching helps two facts but not four: practise 3-4 facts too.

## Check 24 - 2026-12-13 12:15 (later rounds make the model WORSE; and a correction)

Ordinary questions (laptop FITNESS): .86-.91 through round 6; then 10a .67, 11a .50 (10b diverged).  Counting-style maths .66 -> .10 in 11a.  On the PC, nRw2 .38 vs nRw1 .58, and switching recall OFF gives .41: the weights themselves got worse, not the memory reader.  In 10a/11a the training loss ROSE mid-run and did not recover.  No driver/kernel change since 12-10; weight sizes grew only slowly.  Cause not established.
CORRECTION: the laptop's recipe (rq_ctc_lr2.py) has had surprise_w=0.5 in EVERY run, although I told the user the surprise weighting was not in use (miniature: that formula hurts, .29 vs .725).
Test, all from nRw1, wide + gate, ~2.5 h each: 11b base (lr 2e-4, surprise .5) | 11c lr 1e-4 | 11d surprise off | 11e calm (both) + two-fact | 11f calm + two-fact + match | 12a-12e second seeds.

## Check 25 - 2026-12-13 13:10 (SENTENCE CUE WORKS in the full model)

Kaggle full-episode (learned matching, --recall_episode; wide + two-fact practice; from nRw1; 300 min; one run per arm; both learned, 3.8%): two facts (score_multi, 900) **.633 vs .501, +.132 +- .020**; order of telling no longer matters; laptop-style one-fact RECALL .593 vs .527; ordinary .838 vs .800.  The error bar covers test items only, not run-to-run noise.  Four facts (score_long, 450) **.520 vs .418, +.102 +- .027** (nRw1 .269: two-fact practice over 300 min helps long chat by itself).  Big one-fact .679 vs .590 (+.089 +- .020); names .54/.38 vs .30/.28.  Typed: fresh chats 5 of 6 right, long chat 3 + 1 nearly of 6.  Chat on PC .525 vs nRw1 .581.  KEEP (needs a repeat).

## Check 26 - 2026-12-13 14:45 (synaptic stability: "fear of losing what you know")

Looked at (search snippets only, papers not opened): cortex spines are mostly stable after the critical period while hippocampal spines turn over (~95% of CA1 in 30 days); replay/sleep and synaptic consolidation against forgetting rest mainly on models.  Our gap: every connection in the model is equally free to move in every round, and rounds 10a/11a lost ordinary ability.
Built: `stream.py --keep K` - after each step every OLD connection is pulled share K (times the learning-rate fraction) back to its value at the run's start; parts new in the run stay free.  CPU smoke: full pull holds all 101 tensors to 1e-6, no pull does not.  It is uniform, not importance-weighted (the brain's is selective).
Test: laptop 11c_akeep (nSk1, K=1e-4, else identical to 11b) - ordinary answers, maths, memory against 11b.

## Check 27 - 2026-12-13 15:10 (second wide round; combine the two wins)

11b (nRw1 -> nRx1, second wide round, with gate): big one-fact **.821 vs .659 (+.162 +- .022)**, two facts **.563 vs .430 (+.133 +- .022)**, laptop RECALL .800, ordinary .833 (start .867): KEEP, no collapse.  Still order-biased (asked fact first .674, last .448), which the sentence cue removed on Kaggle.  So: queued 11c2 (nRx1 + --recall_episode + two-fact practice -> nTe1) and its control 11c3 (same without cue -> nTv1), next after the keep run.

## Check 28 - 2026-12-13 16:20 (a fault in MY test: PC chat scores were far too low)

Cause: evalout/score_chat.py did not load the counting-answer map (cot_map_t4y.json), so sums the model rightly answers by counting aloud ('ten plus eight => eighteen') were judged against the bare number, in a window too short for them.  Corrected PC ordinary scores: nRw1 .838, nRx1 .813, nKv6 .788, nKe6 .800, nRw2 .475 (the 11a collapse is real).  Laptop and Kaggle logs were never affected.  Fixed in score_chat.py.

## Check 29 - 2026-12-13 17:25 (keep works; NEW GAP: the model cannot update a changed fact)

11c_akeep (nSk1) vs 11b (nRx1), both from nRw1, one run each: ordinary .877 vs .833, maths h2 .723 vs .652, big memory .829 vs .824 (+.004 +- .016), names .80/.61 vs .67/.59.  KEEP (protects the old, memory unhurt).
NEW never-practised test (evalout/score_update.py, a fact told twice with different values): nRx1 newer .23 / outdated .41; nKe6 .29 / .26.  The model does not know which is newer - its memory has no sense of age across sentences.  Brain: hippocampal time cells / temporal context carry when something happened.

## Check 30 - 2026-12-13 17:35 (built: a sense of newness + practice with changed facts)

`--recall_recency` (cfg pipe_recency): each stored moment knows how many sentences ago it was heard; the speech area sets how much that counts (zero at the start = identical model). `--recall_update P`: in P of memory practice the same thing was told before with another value; the newer one is the answer.  Checks: identical at start, training vs live ~3e-7 (with and without the cue), gradient flows, smoke run reloads.  Queue (from nRx1, all with cue + two facts): 11c2 control | 11c4 + changed-fact practice (nUp1) | 11c5 + practice + newness (nUn1).  Judge with evalout/score_update.py (now: newer .23, outdated .41) and the usual memory tests.  Morning 12-14.

## Check 31 - 2026-12-13 18:30 (selective keep; queue reordered to answer sooner)

`--keep_imp N`: from step N each connection is held in proportion to how much it matters (size of its learning signal; average strength still --keep), as the brain protects important synapses more than others (check 26).  CPU smoke: computes, runs; no evidence yet that it helps.  Queue: held the low-rate / calm / calm-match runs (keep already addresses the collapse; matching is on Kaggle); added a second-seed repeat of keep (11c6 base, 11c7 keep) and 11c8 selective keep.  Order: 11c2..c8, then no-surprise (two seeds).

## Check 32 - 2026-12-13 19:12 (built-in matching works too; spare Kaggle time put on changed facts)

Kaggle full-match (--recall_match vs control, from nRw1): big one-fact .690 vs .611 (+.079 +- .021), two facts .640 vs .506 (+.134 +- .023), ordinary .825 vs .738 (control unusually low).  Four facts .576 vs .447 (+.129 +- .027).  Typed long chat 4 + 1 nearly of 6; fresh 5 of 6; ordinary .800 on PC.  Changed facts .336 new / .284 old (no real updating, as expected).  KEEP: at least as big a gain as the learned cue.  Used the remaining Kaggle quota (3.55 h): kernel full-update, 165 min, from nRx1 + cue + two facts + changed-fact practice; arm with the newness signal (nKu1) vs without (nKu0).  Judge: evalout/score_update.py and the memory tests, ~22:30.

## Check 33 - 2026-12-13 20:55 (nTe1: large jump in several-facts recall)

nTe1 (laptop 11c2: nRx1 + learned sentence cue + two-fact practice) vs its START nRx1: one fact .838/.817 (+.021 +- .014), two facts **.796/.563 (+.232 +- .020)**, four facts **.756/.389 (+.367 +- .031)**, changed fact newer .373/.227, ordinary .763/.794.  Typed long chat 6 of 6.  NOT yet split between the cue and the practice: control 11c3 (practice only) ends ~22:20.  evalout/scorecard.py (tests side by side) took 40 min for two models, only a little under one-at-a-time.

## Check 34 - 2026-12-13 21:10 (next round of the best model, with protection)

nTe1 fails most at 'who has it' (.49) and names (.65-.76), and at changed facts (.37).  Queued 11c3a_chain (nTe1 + cue + two-fact practice + keep -> nTe2) ahead of the changed-fact arms, so the best model gets a round overnight; brain analog: keep building on what already works, protecting the old connections.  It is a continuation, judged against its start (nTe1), not a controlled experiment.

## Check 35 - 2026-12-13 22:10 (the user's own tests: generalisation gap, diagnosed)

Fresh brain per question, nTe1: fact then question as TWO turns 8/8 with familiar things; 'two things and ...' in one breath 6/8; ONE fact and its question in one breath (the user's way) 3/8 - never practised (practice always joined two things with 'and').  NEW things (spoon, ladder, prisms): whole answer 1/8 in every form, but the colour right 5-6/8: it cannot SPELL an unfamiliar word ('wagin', 'kandle' are sound-correct).  Probe: evalout/probe_colour.py.
Built build_und4.py: 10600 one-breath fact+question sentences, half with real English words from a 9000-word list (NEW_WORDS kept out); tests data_und_one.pt (familiar), data_und_onenew.pt (never practised).  Arm 11c3b vs control 11c3a (same start nTe1).  Brain note: children learn spelling from seeing many words; ours learns it only from replies.

## Check 36 - 2026-12-13 22:20 (control collapsed again; night protected)

11c3_base_x (two-fact practice, no cue, no keep; from nRx1) COLLAPSED mid-run like 10a/11a (speak-ce .105 -> .182, ordinary .42): so it cannot split nTe1's gain between cue and practice (Kaggle already showed the cue's own +.13 on two facts).  Collapse now in 3 of 7 two-design rounds, never yet with --keep (only 2 finished keep runs: weak evidence).  Added --keep 1e-4 to 11c4 and 11c5 (they stay comparable to each other, no longer cleanly to 11c2).  11c3a (from nTe1, keep) running.

User's chat_fast_optimized.py (tested, evalout/test_chat_opt.py): current models (speech area) same answers with noise removed (18/18, 24/24), ~6% faster per question; older models without one: the compiled step differs from the ordinary step (test_live_step.py: 5.4 at moment 1) and with it off the state after listening is lost (line dropped) -> empty replies.

## Check 37 - 2026-12-14 05:30 (THE CHAT WAS SABOTAGING THE MODEL: a capital letter; correction of Check 35)

Why 'The ball is red. What color is the ball?' failed in chat while the built-in test scored 155/160: the chat voice got the typed capitals, and a capital after a full stop makes Piper start a new sentence with a longer pause.  All several-sentence practice (data_und*, data_recall: 0 capitals) is lower case, so it never heard that pause.  Same 24 questions, nTe2, changing only the recording (evalout/probe_path2.py): capitals 8/24, lower case 24/24, no full stop 19/24.  FIX chat_fast.py one_breath(): lower-case the letter after . ! ? (backup evalout/chat_fast_before_lower.py).  After the fix, your-way familiar: nTe2 8/8 (was 3/8).
CORRECTION of Check 35: I put the failure down to the form never being practised; the main cause was this chat fault.  New words are still not solved (spelling: 1-2/8 whole, colour 6/8).
Single-fact practice (11c3b nTe3 vs 11c3a nTe2, one run each): und_one .969 -> 1.000, new words .088 -> .063 exact (no help with spelling), ordinary .785 -> .865, mathh2 .681 -> .706; full scorecard running.
Lesson for every future test: test through the same path the user uses.

## Check 38 - 2026-12-14 06:25 (overnight results: changed facts move; memory survives pauses)

Scorecard (evalout/scorecard_1214.txt, one run per arm):
- Kaggle practice-with-changed-facts, from nRx1: newer value .616 (practice) / .631 (+newness), start model nRx1 .23.  Two facts .70 (start .56), four .64 (.39), one .77 (.82), ordinary .75/.83 (.81).  Practice with changed facts: KEEP.  Sense of newness (--recall_recency): +0.015 on changed facts, inside noise: not worth adding.
- nTe3 (single-fact practice) vs nTe2: one .892/.876, two .866/.847, four .791/.800, newer .453/.422, ordinary .863/.831.  Small, all within ~1.6 SE except ordinary (one run): keep, harmless.
- Laptop nUp1 (changed-fact practice, keep, from nRx1): ordinary .896, recall .86; full scorecard running vs nTe3.
Pause test (evalout/probe_gap.py, nTe3): tell, idle, ask - colour 8/8, 7/8, 8/8 and name 7/8 after 0, 2, 10 s.  30 s not measured.  So --alwayson does not break memory at these pauses.
nTe3 = best model (CHAT_ME).  NEXT: one round from the better of nTe3/nUp1 with changed-fact practice + single-fact practice together.

## Check 39 - 2026-12-14 06:50 (nUp1: it updates a changed fact)

Scorecard nTe3 vs nUp1 (one run each): changed fact newer .444 -> .793; one .893/.882 (-.011+-.011), two .867/.848 (-.019+-.013), four .782/.798 (+.016+-.021), ordinary .850/.869.  nUp1 had ONE round from nRx1 (two facts .56, four .39, newer .23): the combined recipe (episode cue + two facts + changed facts + keep) does in one round what took the nTe chain two.  Typed changed facts 2/2.  nUp1 = best.  Queued c5b: nUp1 + single-fact practice -> nUb1.

## Check 40 - 2026-12-14 07:25 (spelling = exposure; vocabulary practice being built)

probe_spell.py, nUp1, 'say X' of 24 words per group: never practised 4, 1-2 times 7, 3-9 times 8, 10-49 times 11, 50+ 17 (one model, small groups, but monotone).  In the understanding practice 1170 of 1194 'X is colour' words were seen 1-2 times and many are programming words (u3.more_real comes from code text).  Children meet a word many times before spelling it.
build_vocab.py: 1198 everyday words x 16 (8 'say X', 8 colour questions) = 19168; held-out test words and the user's (triangular, rectangular, prism) excluded.  Plan: 11c5c = 11c5b + data_vocab (from nUp1); control nUb1.  Measure: data_vocab_test, probe_colour (new words stay unseen), ordinary and memory must not drop.

## Check 41 - 2026-12-14 08:15 (focus: how a child learns a spelling; where ours fails)

evalout/probe_ear.py (nUp1, 'say X'): never-practised words - the ear's own letters 5/24, the reply 5/24, either 8/24; words seen 50+ - ear 14/24, reply 22/24.  The ear writes by sound ('arly', 'pleese'); the speech area corrects the words it knows (a lexical route, as in the brain's two reading routes).  So new words are not lost between ear and mouth: the sound alone does not fix the spelling.  No mechanism change indicated; vocabulary (11c5c) is the lever.
Child vs model: Nation, Angell & Castles showed children novel printed words 1, 2 or 4 times; learning rose with exposures and some stuck after one (self-teaching, Share) - https://www.neuroscience.ox.ac.uk/publications/28246 (search summary, full text not read).  Ours needs ~50 for 7 in 10.  GAP: no one-shot store for word forms; all spelling goes through slow weight change.  The hippocampus-like memory holds only the current conversation.  A long-term episode store replayed in sleep is the brain's answer - not built; sleep evidence for SPELLING in children is weak (https://pmc.ncbi.nlm.nih.gov/articles/PMC9748498, not read in full), so not a priority.

## Check 42 - 2026-12-14 09:02 (sense of newness: DROP)

nUn1 (+--recall_recency) vs nUp1 (same, without), both from nRx1: one .874/.880, two .840/.850, four .769/.793 (-.024+-.020), changed newer .753/.796, ordinary .844/.888, maths .695/.713.  Second round without gain (Kaggle nKu1 vs nKu0: +.015 on changed facts, inside noise).  DROP: --recall_recency is not used in further runs.

## Check 43 - 2026-12-14 09:09 (queue order)

No run finished.  Queued 11c5d = next round from nUv1, ahead of c6-12d (seed and ablation repeats of older questions): chain rounds have driven most of the capability gain.  Undo (init nUb1, no vocab) if c5c hurts.

## Check 44 - 2026-12-14 10:23 (an exam through the user's own path)

evalout/chat_exam.py: questions typed as the user types them, through chat_fast, fresh brain each.  nUp1, 10 per skill: fact+question one line 8, two turns 10, two facts 5, changed fact 10, name 6, who has what 6, say a common word 6, addition 10 (61/80).  Two facts looked far below the test's .85, so re-run with 30 items (probe_quiet.py): 26/30, name 18/20 - the 5/10 was chance, and the chat's long quiets between turns (80 moments; practice 10-45) do not hurt (24/30, 19/20 with short ones).  No second chat fault.  Exam now 20 per skill; use it on every new best model.  Weak for this model: saying a common word (the thing 11c5c trains), who-has-what (10 items, re-measure).

## Check 45 - 2026-12-14 12:45 (changed-fact practice makes the newest sentence too loud)

nUb1 (nUp1 + single-fact practice): one .899/.883, two .869/.848, four .820/.789 (each nUb1/nUp1, +1.5-2 SE), changed .813/.789, ordinary .863/.875, chat exam 128/160 vs 131, 'say X' spelling 4/8/8/11/18 by exposure.  LEVEL; best stays nUp1.
Chat exam found two facts 12-14/20: it always asks the FIRST.  probe_order.py (30 pairs): nUp1 first 22 (7 times the OTHER fact's colour), second 29; nTe3 (no changed-fact practice) 27 / 26.  Practice: every changed fact ended with the newest sentence being the answer (44% of memory practice had newest = answer, 19% older).  In the brain, recall is cued by content; recency is only a tie-breaker between memories that match.
FIX --recall_update_mix 0.5 (stream.py; off = unchanged): half the changed facts also mention another thing, between or after.  Queued 11c5e (nUv1 -> nUm1), control 11c5d (same, without).  Judge with probe_order, score_update, score_multi.  KEEP if first-fact recall rises and changed-fact stays.

## Check 46 - 2026-12-14 14:30 (word practice barely works - and Check 40's explanation was wrong)

c5c nUv1 (nUp1 + single-fact + 1198 words) vs c5b nUb1 (same without the words), one run each: data_vocab_test .363 -> .388; probe_vocab (48 practised words, chat) 19 -> 23; 'say X' exactly as practised .340 -> .420 (probe_trained.py).  Each word was drawn ~120 times (19168 of 203803 pool, 26k steps): NOT a lack of repetition.  It does not even learn the recordings it trained on.
CORRECTION: the exposure trend of Check 40 was confounded (the 50+ words are short school words).
Suspects: --keep 1e-4 (pull back to the start with a time constant of 10,000 steps: new spellings are pulled out as fast as they go in), the speech area's size, the small share of loss a single spelling gets.  Test queued: 11c5f = c5c's recipe from nUp1 with --keep 0 (nUk0); control nUv1.
Also in c5c: ordinary chat .858 -> .808, maths .759 -> .635 (full scorecard running).

## Check 47 - 2026-12-14 14:52 (word practice: DROP - it hurts memory)

nUv1 vs nUb1 (control): one .849/.896 (-.047+-.014), two .806/.872 (-.067+-.015), four .767/.820 (-.053+-.020), changed .747/.816, ordinary .781/.888, chat exam 126 vs 128; spelling 54/120 vs 49/120 by exposure groups, never-practised 7 vs 4 (small).  DROP data_vocab.  9% extra single-word practice for a small spelling gain costs memory and ordinary answers: the speech area (1024 units) may be the limit - new items push old ones out.  In the brain new words go first into a fast store (hippocampus) and reach cortex slowly, interleaved, during sleep - exactly to avoid this (complementary learning systems).
(16:36: a second round with words, nUv2: vocab test .388 -> .494, recall back to .853, but ordinary chat .808 -> .696 and maths .635 -> .592 - spelling is learned slowly, at the cost of what it could already answer.)
Queue now: c5d (running, has the words), c5e_a = nUb1 next round without words (nUc1), c5e_b = same + --recall_update_mix (nUm1), c5f = words with keep 0 (diagnostic), then c6-12d.  The old c5e moved to held.

## Check 48 - 2026-12-14 (why the dopamine tests failed; measured on the saved start model /tmp/iso9/A.pt, 400 tries per temperature)

Even the PERFECT checker barely learns (.05 at 400 steps, .28 at 1200), so the limit is trial-and-error learning in this setup, not the dopamine signal.
- Reward is rare: a tried name letter is right 3.0% of the time.
- Exploration is narrow: 'i' 29%, 's' 26%, space 22%, nothing 18% of tries.  At temperature 2 the fixed words break (0% say 'your name is ').
- FAULT IN MY TEST: credit is given by COUNTING letters spoken; only 50% of tries say 'your name is ' correctly first (temperature 1), so about half the rewards can land on the wrong name position.
- Own-signal reward is capped by the look: ear labels sound 94% right, but what the ear heard where the memory looks gives only 27% of name letters (supervised recall reaches .99).
- The task asked reward to BUILD a skill (memory of sound -> spelling), not to choose among skills.  A yes/no per letter carries far less than a target.  All later variants (surprise, fear, NoGo) changed the signal's strength, none of these.
If tried again: align credit to the words, give a copy path so reward only has to open it, or use reward to choose WHAT to practise and store.  Earlier 'dopamine does not work' was too strong a reading of a flawed test.

## Check 49 (2026-12-14 17:25): reward again, on a finished model
The faults of the miniature test (Check 48) are removed: it starts from nUp1, which already has the skill, so rewards are common.
- Task: conversations with earlier turns (two facts, changed fact), the thing it often gets half right.
- Exploration: it speaks as usual, but each letter is drawn at its start and held. Calibrated on the PC: temperature 0.7-1.0 gives about half right and both outcomes on the same question in 5-6 of 8 (32 tries each, one sample).
- Signal: one "good"/"no" per whole reply; a try is compared with 3 other tries at the same question. No practice with answers.
- Only the speech area, memory look and mouth learn; `--keep 1e-4` pulls toward the start.
- Control: the same run with the verdicts shuffled (nDs1 vs nDa1). 40 min each, start about 18:47.
- Smoke-tested on the CPU only (weights move in the speech area, not in hearing/core). The GPU path is untested.
- The verdict comes from comparing text with the right reply (a perfect checker), not from a separate dopamine model or the brain's own signals. That is the next arm if this one works.

## Check 50 (2026-12-14 17:41): why the first of two facts gets lost (lesion test on nUp1)
evalout/probe_lesion.py, 24 pairs, same question with the recall memory allowed to see:
| asked about | both | only the right fact | only the other | neither |
|---|---|---|---|---|
| first | 15 | 24 | 0 (23 other's colour) | 2 |
| second | 24 | 24 | 0 (23 other's colour) | 3 |

Storing and reading work, and the answer comes from the recall memory (not from the speech area's running state). The fault is only in WHICH memory is chosen, and only toward the newest.
Brain: the choice is a competition between memory traces (event boundaries and pattern separation keep them apart). Next: whether the sentence cue ranks the sentences wrongly or too weakly.

Result (17:57, evalout/probe_gain.py, same 24 pairs; the sentence cue's weights times k, no training): first/second right
x0: 18/17 | x0.5: 17/23 | x1 (as is): 15/24 | x1.5: 16/24 | x2.5: 13/23. NO GAIN (35-40 of 48 at every setting). The cue is needed (second falls to 17 without it) but it ranks the older sentence wrongly and a stronger one leans further to the newest. So this needs learning, not a setting. Watch first/second on nUm1, nDa1, nDs1 (baseline 15/24, 24/24).

## Check 51 (2026-12-14 18:12): the practice itself favours the newest fact
evalout/practice_order.py (3000 streams): in practice conversations with 2+ facts the NEWEST told sentence holds the answer in 64% (changed-fact practice makes it so); 54% with --recall_update_mix 0.5. So "newest" is a habit the data teaches - the brain learns the same base rates.
Built `--recall_first q` (with two facts, the older one is asked about q of the time; 0.5 = unchanged). 0.85 gives 39% newest.
Queued from nUp1, 50 min each (short pilot, one variable): 0c_even (nFe1, 0.5) vs 0d_older (nFo1, 0.85), mix off; after the reward runs, done about 22:00.
Judge: `python evalout/probe_gain.py pilot/<m>.pt 12 24 1` (baseline nUp1 first 15/24, second 24/24). KEEP if first rises clearly and second stays >= 22/24.

## Check 52 (2026-12-14 19:20): reward runs crashed (memory) and were re-queued; nUc1 scored
- Both reward runs died at their second update: CUDA out of memory. The frozen core still kept its backward buffers and every update had a new length, so the 6 GB card filled. Fixed: a frozen core keeps nothing (pipes_fast.run_core), updates are padded to one shape (640 moments), rl_bs 24 -> 16. CPU fast-core smoke passes; the GPU is still untested with the fix.
- nUc1 (c5e_a, one more ordinary round from nUb1): chat .858 -> .844, maths .759 -> .759, recall .853 -> .880 (n=150): level, not promoted. First/second fact (probe_gain x1, 24 pairs): 18/24 and 24/24 (nUp1 15 and 24). It is the control for nUm1.

## Check 53 (2026-12-14 20:10): even-order pilot scored; reward run's second bug
- nFe1 (50 min from nUp1, --recall_first 0.5, mix off): first/second 17/24, 22/24 (nUp1 15 and 24), recall .847, chat .835: level. It is the control for nFo1 (older-heavy), due ~22:20.
- Reward run: one update in ~250 had a non-finite gradient, which turned every weight into not-a-number (stream.py's main loop skips such steps; rl_update did not). Added the same guard; the runner's retry resumes from its autosave with it.

## Check 54 (2026-12-14 21:33): reward on a finished model - no gain on the practised skill
nDa1 (40 min of good/no from nUp1), scorecard_1214f, nUp1 -> nDa1, paired:
- practised skills: two facts .848 -> .842 (+-.008), changed fact newer .791 -> .769, first/second 15,24 -> 17,23 of 24. NO GAIN.
- others: one fact .884 -> .880, four facts .789 -> .820 (+.031 +-.014), ordinary .869 -> .900. Cannot be credited to reward before the shuffled control (nDs1) is scored.
- In training the right rate stayed flat (.69/.71/.72/.70 by quarter). The speech side changed very little (~780 updates, learning rate x0.25, a third of the questions gave a signal).
nDs1 crashed three times on GPU memory; re-queued to finish from its autosave (~22:25).

## Check 55 (2026-12-14 22:09): a stronger dose of the reward, with its control (overnight)
Since nDa1 barely changed, the next question is whether the reward signal was too weak rather than useless. Queued after b_mix: 11c5e_e_reward_hi (nUp1->nDa2) and f_shuffled_hi (nDs2): learning rate x1.0 (was x0.25), 60 min (was 40). DROP reward in this form if nDa2 does not beat nDs2 on two facts / changed fact.
Also: a reward conversation longer than 640 moments is now drawn again (the odd long one filled the 6 GB card and crashed the control). Passes the CPU smoke; not yet on the GPU.

## Check 56 (2026-12-14 22:52): older-heavy practice - no clear gain
nFo1 (--recall_first 0.85) vs its control nFe1, both 50 min from nUp1: first/second 18/24, 24/24 vs 17/24, 22/24 (probe_gain seed 12); memory recall .840 vs .847, ordinary .860 vs .835. All within noise: no clear gain. A second seed was started but did not finish (too slow while the scorecard ran); redo in the morning if it matters. nDs1 (shuffled control) finished; scorecard nUp1 vs nDs1 -> evalout/scorecard_1214g.txt.

## Check 57 (2026-12-15 05:02): the reward carries information; credit only the letters that vary
Overnight results, scorecards paired against nUp1 (noise of the same model between two scorecard runs: ordinary .869 vs .850, others within .005):
- nDs1 (SHUFFLED verdicts, learning rate x0.25): one fact .883 -> .833 (-.050 +-.012), two facts -.033 (+-.011), four facts -.049 (+-.016), changed fact .798 -> .738. Random nudging damages memory.
- nDa1 (real verdicts, same dose): one -.004, two -.006, four +.031, changed -.022. So the real verdicts are worth about +.04..+.08 on every memory test against random ones (that is the control), but they did NOT beat the untouched start.
- Dose x4 (lr x1.0, 60 min), in-training right rate by quarter: real .62 / .62 / .65 / .67 (an early dip, then it climbs), shuffled .58 / .22 / .17 / .18 (collapses). Real reward learns; the noise dominates at first. Scorecards nUp1/nDa2/nDs2 running (scorecard_1215b.txt).
- Diagnosis: most letters of a reply are the same in every try ("the cup is "), so their credit is pure noise. Built `--rl_variable`: only letters that differ between the tries at the same question get the verdict (songbird: the variable syllables are the ones credited). CPU smoke ok.
- Queued after c5f (60 min each, lr x0.5, from nUp1): x_var_reward (nDv1) and y_var_shuffled (nDw1). Judge: two facts, changed fact, first/second vs nDw1 and vs nUp1.
- nUm1 (mix) final tests: ordinary .856, recall .867 vs nUc1 .844 / .880; scorecard_1215a.txt pending. nFo1 (older-heavy): no clear gain (Check 56).
- The night-work prompts (dopamine miniature) did not run overnight (internet off, the prompts arrived together at ~04:50); the laptop reward runs above replaced them.

## Check 58 (2026-12-15 05:43): strong dose of reward - still no gain
scorecard_1215b, paired against nUp1 (lr x1.0, 60 min): real verdicts nDa2: one fact -.017 (+-.012), two facts -.021 (+-.014), four facts -.011 (+-.020), changed fact .798 -> .744, ordinary .850 -> .813. SHUFFLED nDs2: collapsed (one fact .129, two .100). So the real verdicts keep the model near the start while random ones destroy it, but this form of reward (every letter credited) gives NO gain at either dose (x0.25: level; x1.0: slightly worse). Verdict: DROP the plain version; the variable-letter version (x_var_reward vs y_var_shuffled, queued) is the last test of this idea before changing the approach.

## Check 59 (2026-12-15 06:08): "fear of loss" (keep) is worth a lot - c5f scored
c5f (nUp1 + word practice, --keep 0, nUk0) vs c5c (the same with --keep 1e-4, nUv1), final tests: chat .606 vs .808, maths .248 vs .635, memory recall .733 vs .833, und_col .890 vs .930, und_who .780 vs .875. Without the pull back toward the start model, new practice wipes a lot. One run each, but the gaps are far outside the noise seen elsewhere (.02-.05): keep stays ON in every run, and the old keep-seed repeat (11c7_keep_s1) is redundant: moved to ~/ctm/held (my own job). Still queued: c6 (base seed 1) / 11d / 12d (surprise ablation, two seeds), c8 (keep by importance), var reward pair running.

## Check 60 (2026-12-15 06:25): the mix fix helps the first fact (interim); nUc1 beats nUp1 on memory
- scorecard_1215c, nUc1 -> nUm1 (mix 0.5, the changed-fact practice with another thing mentioned): one -.003 (+-.010), two -.006 (+-.010), four +.029 (+-.017), changed .838 -> .836, ordinary .825 -> .900 (noisy, +-.03). First/second of two (probe_gain seed 12, 24 pairs): nUm1 22/24, 24/24 vs nUc1 18/24, 24/24 vs nUp1 15/24, 24/24. The targeted weakness moves toward the fix; a second seed (99) timed out under load and is to be redone alone.
- nUc1 vs nUp1 (separate scorecards, same tests): one .914 vs .884, two .890 vs .844, four .833 vs .791, changed .838 vs .798; ordinary .825 vs .85-.87 (noise). Memory is better after the extra rounds. Direct paired scorecard nUp1 vs nUm1 is running (scorecard_1215d.txt); decide CHAT_ME afterwards (candidates nUm1, nUc1).

## Check 61 (2026-12-15 07:12): more rounds of memory practice, with a dose test
nUm1 is the best model (Check 60). Rounds from nUp1 gave real gains (+.03 one/two facts, +.04..+.07 four facts) but from nUc1 to nUm1 memory was level: it may be plateauing or limited by dose. Queued from nUm1 (150 min each, same seed 1): z1_ctl_round (nUn1, unchanged recipe, also measures run-to-run noise) and z2_dose_round (nUq1: memory practice 30% of streams instead of 15%, two facts 80% instead of 50%, older fact asked 60%). KEEP the dose if nUq1 beats nUn1 on two facts / four facts / changed fact by more than the paired error (about .012-.02) without losing ordinary questions. They run before the old surprise/keep ablations (c6, c8, 11d, 12d), which now finish about 23:45.
Thought for later (sleep replay): the brain replays what it got wrong. Failure-mining from the training conversations would need ~15 min of CPU per model; not built, because the two cheaper tries to fix the first-fact choice (older-heavy order, cue strength) gave nothing.

## Check 62 (2026-12-15 07:14): the lower-noise reward (variable letters only) - no gain; reward-by-REINFORCE dropped
scorecard_1215e, nDv1 (real verdicts, only differing letters credited, lr x0.5, 60 min) vs nUp1, paired: one +.006 (+-.011), two +.009 (+-.011), four -.011 (+-.017), changed .791 -> .780, ordinary .881 -> .888. All inside the noise. Training right rate by quarter .667 / .683 / .725 / .706 (small rise after an early dip).
Verdict: four forms of reward learning now (miniature from scratch; on nUp1 at lr x0.25, x1.0, and credit-only-varying letters at x0.5): the verdicts carry information (shuffled ones damage, real ones do not) but nothing improves the practised skills. DROP trying REINFORCE on letters. The control nDw1 is still running (ends ~07:50, one more number only; no gain can be claimed from nDv1 anyway).
What is left of the idea (not built): use the verdict to CHOOSE what to practise (replay of failed conversations) or what to store, not to nudge letter probabilities; and a heard 'good'/'no' from the user in live chat.

## Check 63 (2026-12-15 08:28): which two-fact cases fail (nUm1, 450 cases of the test set, evalout/probe_multi_cases.py)
Right .878. Asked fact told first: .856 (202/236), told last: .902 (193/214). Pairs whose two thing-phrases look alike (text similarity >= .6): .818 right (n=77) vs .890 for the rest. So similar-sounding things explain only a little (about .07, 77 cases); the errors are spread over all cases: a general "choice" noise of about 10-14%, a bit worse for the older fact. Not an ear problem. Dose test (z2) is the matching attempt; no new idea built.

## Check 64 (2026-12-15 09:11): sharper competition between memories (a stand-in for inhibition) - no gain
nUm1, 24 pairs seed 12, the recall look's query weights (rc_q, rw_q) times k, no training: k=1 22/24 + 24/24 = 46; k=1.6: 21 + 23 = 44; k=2.5: 20 + 24 = 44. Sharper winner-take-all does not fix the choice errors (Checks 50, 63): the wrong memory is picked with confidence, not blended. With the cue-strength test (Check 51) that is three settings tried; stop tuning this by hand, the dose test (z2) is the next evidence.

## Check 65 (2026-12-15 11:30): one more unchanged round from nUm1 = plateau
scorecard_1215f, nUm1 -> nUn1 (same recipe, seed 1, 150 min), paired: one fact +.007 (+-.010), two facts +.010 (+-.010), four facts +.016 (+-.014), changed fact .836 -> .836, ordinary .8875 -> .900. All four memory numbers lean up but none beats its error: the plain-rounds gains have run down to about +.01 per round (nUp1 -> nUc1 was +.03..+.045; nUc1 -> nUm1 +0..+.03). nUm1 stays the chat model; nUn1 is the CONTROL for the dose test (z2, due ~13:00).

## Check 66 (2026-12-15 12:10): the ear vs the speech area on new words (nUm1, evalout/probe_ear.py, 24 words per group)
Never-practised words: the ear's own letters right 5/24, the reply right 7/24, either 10/24. Words practised 50+ times: ear 18/24, reply 21/24, either 23/24. The ear's errors are sound-to-letter slips ('imbeds' for embeds, 'hedtings' for headings, 'mayal' for mile); the speech area is no better and sometimes worse ('mal', 'imads'), and the two make DIFFERENT errors on 5 of the 10 hits. So spelling a new word is a limit of the ear/sound-to-letter map, not of memory or the speech area; more rounds on the same vocabulary will not fix it (practised words are fine: 21/24). A fix would need many more distinct words heard (more vocabulary in the practice set), not more memory rounds. Not built this hour; the ear is also mid-sentence noisy (a stray 'p'/'y' before 'say' is the ear firing on the onset).

## Check 67 (2026-12-15 13:45): double memory-practice dose helps a little (nUq1 vs its control nUn1)
scorecard_1215g, paired, both from nUm1 with the same seed 1 and 150 min; the only difference is the dose (memory streams 30% not 15%, two facts 80% not 50%, older fact asked 60% not 50%): one fact .918 -> .934 (+.017 +-.009), two facts .894 -> .917 (+.022 +-.010), four facts .891 -> .904 (+.013 +-.014), changed fact .838 -> .840, ordinary .8875 -> .8875 (no loss). End-of-run recall .927 vs .887. Direction is the same on all memory tests, two of three about 2 sigma: a small real gain, not large. Against nUm1: +.023 / +.032 / +.042 / +.004. First/second not yet probed.
Queued (laptop, before the old ablations): z3_dose_cont (nUq1 -> nUr1, same dose: does it keep climbing?) and z4_dose_high (nUm1 -> nUs1, memory streams 50%, two facts 100%: dose-response against nUq1/nUn1). chat_exam on nUq1 running here; Chat exam nUq1 134/160 (= nUm1): two facts then ask 17/20 (was 12), who has what 14 (16), say a common word 8 (11), a changed fact 18, my name 17. CHAT_ME now points at nUq1.

## Check 68 (2026-12-15 14:10): first-of-two-facts probe on nUq1 - not better than nUm1
probe_gain, 24 pairs, plain (k=1). nUq1: seed 12 first 19/24, second 24/24; seed 99 first 18/24, second 23/24. nUm1: seed 12 22/24, 24/24; seed 99 17/24, 24/24. So the first-fact choice is the same within the probe's noise (+-3 of 24; sum 43+41 vs 46+41). The dose gain on the 900-case two-fact test (+.022) is therefore not showing up as a better choice of the OLDER fact in this small probe; the larger test (testbig, 450 cases split by order: nUm1 .856 older / .902 newer) is the better place to look, run on nUq1 when the machine is free.

## Check 69 (2026-12-15 15:08): where nUq1's two-fact gain sits (same 450 cases as Check 63)
nUq1 .916 (nUm1 .878). Asked fact told first (the older): .894 (211/236) vs .856; told last (newer): .939 (201/214) vs .902. Alike-sounding pairs: .870 vs .818; others .925 vs .890. The gain is spread evenly (about +.035 in every slice), not a fix of the order bias (older still ~.045 below newer, as before). Consistent with dose giving the model a generally sharper memory choice; the small 24-pair probe (Check 68) was just too noisy to see it. Sample is 450 of 900, one seed: treat as +-.015.

## Check 70 (2026-12-15 16:08): did the double dose cost the ear? (probe_ear, 24 words per group, same words as Check 66)
nUq1 vs nUm1. Never-practised words: ear 3/24 (5), reply 9/24 (7). Practised 50+: ear 14/24 (18), reply 20/24 (21). The reply is level (differences of 1-2 words are noise at n=24) but the ear's own letters look a little worse on practised words (14 vs 18, about 1.5 sigma). The exam's 'say a common word' also fell 11 -> 8. Together this is a weak hint that the memory-heavy mix takes practice away from plain hearing/spelling. Not enough to act on; z3 (nUr1) and z4 (nUs1) will show whether it grows with dose: if the ear or the common-word item keeps falling, mix some ordinary vocabulary practice back in (ordinary questions on the scorecard are still level, .8875).

## Check 71 (2026-12-15 17:32): another double-dose round (nUr1 vs nUq1) - gains shrinking; the ordinary-question dip was noise
scorecard_1215h, paired: one fact +.004 (+-.008), two facts +.017 (+-.009), four facts +.004 (+-.010), changed fact .838 -> .838, ordinary .844 -> .850. Recall at the end of the run .940 (.927). The end-of-run ordinary score of .8375 (was .883) did NOT repeat on the paired scorecard (nUq1 itself scores .844 on this sample vs .8875 on the previous one: ordinary questions move about +-.04 between samples, so a drop in that column alone means nothing). Reading: dose rounds from nUm1 gave +.02..+.04 once (nUq1), the second dose round only +.00..+.02: diminishing returns, as plain rounds (Check 65). CHAT_ME stays nUq1 (nUr1 is not clearly better). Open: the higher dose arm nUs1 (z4, ends ~19:20) tests whether MORE dose in one round beats the same dose repeated.

## Check 72 (2026-12-15 18:27): CORRECTION to Check 71 - the ordinary-question cost of dose is probably real; the scorecard's ordinary column was too noisy
The scorecard scored ordinary questions with only 2 repetitions of 80 phrasings (160 answers, error about +-.03 and it differed between scorecard runs). Re-scored with 8 repetitions (640 answers; evalout/score_chat.py, CHAT_REPS, now the default): nUm1 .900, nUq1 .877, nUr1 .831 (the training-end test with 6 reps: .856 / .883 / .8375 for nUm1 / nUq1 / nUr1, agreeing on nUr1). So each extra dose round costs ordinary questions (about -.02, then -.045) while memory gains .03 then .01. I was wrong in Check 71 to call the nUr1 dip noise. Trade-off: nUq1 gives +.03 memory for -.023 ordinary vs nUm1 (the chat exam was level, 134/160 both); nUr1 is not worth it. CHAT_ME stays nUq1 for now. Fix to try next: keep the ordinary practice share when the memory share goes up (the dose arm takes it from ordinary), i.e. dose rounds with a larger ordinary/vocab mix, or fewer memory streams but harder ones. nUs1 (z4, 50% memory) will probably show the cost even more: judge it on the 8-rep ordinary score.

## Check 73 (2026-12-15 19:05): queued z5_recover (nUq1 -> nUt1): a plain round after the dose round
Since dose rounds cost ordinary skill (Check 72), z5_recover trains nUq1 with the PLAIN recipe (the z1 recipe: memory streams 15%, two facts 50%, seed 1, 150 min) to see whether ordinary questions come back without losing the memory gain. Compare on the 8-rep ordinary score and the scorecard: nUt1 vs nUq1 (and vs nUn1 = nUm1 + one plain round, ordinary .885 train-end test). KEEP nUt1 as the chat model only if memory stays >= nUq1 - .01 and ordinary is back near .90. It runs after z4_dose_high (ends ~19:20), ahead of c8/11d/12d; ends ~21:55. If it works, the schedule is 'dose round, then plain round' alternating.

## Check 74 (2026-12-15 20:35): stronger dose in ONE round (nUs1) - best memory so far, ordinary cost like nUq1
scorecard_1215i (ordinary now 8 reps), all from nUm1, seed 1, 150 min. Paired vs the plain-round control nUn1: nUs1 (memory 50%, two facts 100%) one fact +.027 (+-.009), two facts +.033 (+-.009), four facts +.027 (+-.015), changed fact .840 -> .860, ordinary .886 -> .852. nUq1 (30% / 80%) vs nUn1: +.012, +.019, +.022, .840 -> .840, ordinary .886 -> .855. So memory rises with dose per round (nUn1 < nUq1 < nUs1: two facts .898 / .917 / .931); ordinary falls by about .03 for ANY of the dose arms and not further with more dose (.855 vs .852), so the cost is already paid at the lower dose. One seed each: treat as +-.015.
Next: z5_recover (plain round on nUq1, ends ~21:55) and z6_recover_hi (plain round on nUs1) say whether a plain round buys ordinary back without losing memory; z7_dose_high_s2 (nUm1 -> nUu1, nUs1's recipe with seed 2) says whether the dose gain repeats. Queue now: z5, z6, z7, c8, 11d, 12d (to ~11:00). chat_exam nUs1 137/160 (nUq1 134, nUm1 134; common word 11/20, two facts then ask 16/20); CHAT_ME now points at nUs1.

## Check 75 (2026-12-15 22:50): a plain round after the dose round (nUt1 vs nUq1) - a trade, not a free recovery
scorecard_1215j (ordinary 8 reps): nUt1 (nUq1 + plain round, seed 1) vs nUq1: one fact +.001 (+-.008), two facts -.016 (+-.009), four facts -.011 (+-.014), changed fact .838 -> .853, ordinary .859 -> .873. nUn1 (nUm1 + one plain round) for reference: .920 / .894 / .884 / .836 / .8875. So the plain round wins back about half of the ordinary skill (+.014 of the .03 lost) and loses about as much memory (-.016 on two facts, 1.7 sigma); nUt1 lies between nUq1 and nUn1 on the memory/ordinary line. There is no free recovery from alternating. The better question is the level of the dose: ordinary 'cost' of about .03 buys about +.03 memory. Chat stays on nUs1 (exam 137/160). Waiting for z6 (plain round on nUs1) and z7/z8 (seed 2) before judging whether the schedule 'dose then plain' beats 'dose only'.

## Check 76 (2026-12-16 05:55): the strong dose repeats on seed 2, and 'dose then plain' recovers ordinary skill (scorecard_1216a)
Paired vs nUs1 (first column of the scorecard; ordinary with 8 reps): nUu1 (nUm1 + strong dose, seed 2): one .957 (+.006 +-.007), two .941 (+.011 +-.007), four .920 (+.013 +-.013), changed .871, ordinary .867. nUv1 (nUs1 + plain round): .933 (-.018 +-.008), .921 (-.009 +-.008), .904 (-.002 +-.012), changed .871, ordinary .900. nUn1 (plain-round control, seed 1): .920 / .894 / .884 / .836 / .8875.
Reading. (1) REPLICATION: the second seed of the strong dose is as good as the first, and about +.04 above nUn1 on one/two/four facts (.957/.941/.920 vs .920/.894/.884): the dose effect is real, not a lucky seed. (2) Dose-then-plain (nUv1): memory is +.013 / +.027 / +.020 above nUn1 and ordinary .900 is at or above nUn1 (.8875), changed fact .871 (nUn1 .836): it is better than the plain-rounds-only model on every row, the cost of the dose is gone and half the memory gain is kept. The earlier plain round on the SMALLER dose (nUt1, Check 75) lost memory and only half the ordinary: the stronger dose before it matters. (3) nUu1 has the most memory and the best changed fact; nUv1 the best ordinary; chat exams of both running here (nUs1 137/160).
Queued (laptop, ahead of c8/11d/12d; control against compounding): z9a_dose_cycle2 (nUv1 -> nUx1, strong dose, seed 3), z9b_plain_cycle2 (nUx1 -> nUy1, plain, seed 3), z9c_plain_ctl (nUn1 -> nUz1, plain, seed 3). Judge: nUy1 vs nUv1 (does a second cycle still gain?) and nUy1 vs nUz1 (cycle vs a second plain round). Queue ends ~03:30 Thu.

## Check 77 (2026-12-16 06:10): chat exams of nUu1 / nUv1 - exam too coarse to pick between them
chat_exam (160 items, 8 skills x 20): nUs1 137, nUq1 134, nUm1 134, nUu1 133, nUv1 130. Skill by skill the numbers wander +-3 between models (two facts then ask 12-17, who has what 14-16, common word 8-11) with no pattern that follows the scorecard; 20 items per skill cannot separate models .01-.03 apart. The scorecard (900/900/450 cases, paired) is the real evidence; the exam is only a sanity check that nothing broke. CHAT_ME stays on nUs1 for now (no reason to flip on exam noise); the choice between nUs1/nUu1 (more memory) and nUv1 (ordinary skill back) is a taste decision for the user, not a measured gain, so I keep the one the chat exam likes best until the cycle-2 results (z9) say which line keeps improving.
Also done: z8_recover_s2 (nUw1 = nUu1 + a plain round, seed 2) finished 05:32; scorecard_1216b (nUu1 / nUw1 / nUv1 / nUn1) running here, ~07:05; it shows whether dose-then-plain repeats on seed 2. c8_keepimp is running on the laptop (from 05:32), then z9a/b/c, 11d, 12d.

## Check 78 (2026-12-16 07:05): dose then plain on seed 2 - memory stays, the ordinary recovery did NOT repeat
scorecard_1216b (paired vs nUu1): nUw1 (nUu1 + plain round, seed 2): one .951 (-.007 +-.007), two .932 (-.010 +-.007), four .907 (-.016 +-.012), changed .887 (nUu1 .871), ordinary .844 (nUu1 .867). Against the plain-round control nUn1 (.920 / .894 / .884 / .836 / .8875) nUw1 is +.031 / +.038 / +.023 on facts and +.051 on the changed fact, but its ordinary skill is still BELOW the control (.844 vs .8875). Seed 1 gave the opposite: nUs1 .845 -> nUv1 .900. Ordinary after the dose-then-plain pair: .900 (seed 1) and .844 (seed 2), mean .872; dose only .845 / .867 (mean .856); plain-only control .8875. So: (1) the memory gain survives the plain round on both seeds (+.02..+.05 over the control on every fact test); (2) the ordinary skill is only partly regained, on average about half of the .03 cost, with a seed-to-seed spread of .05, so the earlier 'full recovery' (Check 76) was partly luck. The ordinary column needs more repeats than the memory columns; the z9 cycle (seed 3) adds a third pair.
Chat remains on nUs1 (137/160); nUw1 (changed fact .887, memory .951/.932) is not better than nUu1 overall.

## Check 79 (2026-12-16 08:15): dose-then-plain inside ONE run (--recall_switch), queued
Sleep/replay reading (Springer Nature Communications 2022 sleep-like replay in artificial networks, https://link.springer.com/10.1038/s41467-022-34938-7; spiking-network sleep study https://pmc.ncbi.nlm.nih.gov/articles/PMC9636926; complementary learning systems review): learning a new thing while interleaving old things (replay) is what keeps old skills; the brain replays old and new together. Our 'dose then plain' is the same idea in two rounds (300 min). Search gave no direct evidence on prioritising WEAK memories for replay (open).
Built and smoke-tested (CPU, 3 min): stream.py --recall_switch F --recall_p_end P --recall_multi_end M: at fraction F of --minutes the memory practice switches from the dose (e.g. 50% of streams, two facts 100%) to a plain mix (15% / 50%) inside the SAME run, so the pair costs 150 min instead of 300. Defaults change nothing (backup evalout/stream_before_switch.py; laptop copy synced, md5 664ead4b241dea691a0a6b529b8d9b0d; laptop backup held/code_before_switch_stream.py; the running job is untouched).
Queued: 450611_11c5f_z10_inrun_switch (nUm1 -> nUa2, seed 1, 150 min, dose until 50% then plain), next after c8. Judge on scorecard + 8-rep ordinary against nUs1 (dose only, 150 min), nUv1 (dose then plain round, 300 min) and nUn1 (plain, 150 min): a win = memory near nUv1/nUs1 and ordinary near nUn1, at half the laptop time of nUv1. Queue now: c8 (ends ~08:05), z10, z9a, z9b, z9c, 11d, 12d (to ~06:30 Thu).

## Check 80 (2026-12-16 08:25): selective keep (keep_imp) - promising on the end tests, but one run each and unequal steps
11c8_keepimp (nSi1: keep 1e-4 + keep_imp 500) vs 11c_akeep (nSk1: uniform keep 1e-4), both from nRw1, seed 0, 150 min, end tests of the training logs: ordinary phrasings FITNESS .931 vs .877; maths mathu .961 vs .956, mathh .677 vs .685, mathh2 .677 vs .652; recall .840 vs .820 (n=150); und tests mixed (col .960 vs .975, who .885 vs .860, say .356 vs .313, new .148 vs .037, farme .26 vs .18). Criterion of experiment 27 ('ordinary/maths not below uniform, memory above') is met in direction. CAUTION: keepimp made 32,525 steps in 150 min, nSk1 only 23,600 (the laptop ran at a different speed then), so the better ordinary score may just be 38% more training; one run each. Verdict: NOT a gain yet. Queued the equal-condition repeat on seed 1: 11c7_keep_s1 (uniform keep, moved back from held, nSk2) and 11c8b_keepimp_s1 (nSj1), back to back at the end of the queue (~21:00 and ~23:35 Thu); compare the two on iterations as well as scores.
Also: z10_inrun_switch (nUa2) started 08:05, ends ~10:40.

## Check 81 (2026-12-16 09:35): the ordinary-question column now has a PAIRED error - the dose cost is about 1.5-2 sigma, not settled
evalout/score_chat.py (8 reps by default) now prints a paired error against the first model (per-answer hits clustered by phrasing; stream.py keeps them in EACH; backup evalout/stream_before_each.py, score_chat_before_paired.py; the laptop copy of stream.py is NOT changed for this, it only matters for scoring on this PC). At 2 reps the paired error is +-.04; at 8 reps (4 threads, one run): vs nUm1 (.9016): nUq1 .8547 (-.047 +-.024), nUs1 .8516 (-.050 +-.034), nUn1 .8875 (-.014 +-.030). So the ordinary cost of the dose is about 2 sigma for nUq1 and 1.5 for nUs1, the plain-round control is not distinguishable from nUm1: a probable cost of about .03-.05, not a firm one. Also a warning: the same model gives different ordinary scores with different thread counts / batching (nUq1: .877 alone, .855 / .859 / .844 inside scorecards), a numeric-noise spread of about .02; compare models only inside one scorecard call, never across calls. The memory columns have paired errors of .007-.015 and are solid; the ordinary column is the weak link in every conclusion about the 'cost' (Checks 72, 76, 78). A bigger ordinary test (more phrasings, not more reps of the same 80) would sharpen it; data_p16u.pt has the 80 phrasings only.
z10_inrun_switch: switched to the plain mix at 75.0 min as designed; ends ~10:40.

## Check 82 (2026-12-16 10:15): LEAK in the ordinary test found and removed (9 of 80 prompts were in the maths training data)
data_p16u.pt (the 80 'unseen' ordinary phrasings used by every scorecard and every training-end FITNESS) has 9 prompts whose exact text is also in data_math.pt / data_math2.pt (training): '#3 what is twelve take away one', 'nine plus zero', 'what comes after fifteen', 'two plus three', 'what number follows eighteen', 'seven plus two', 'three plus five' (x2), 'seven plus five'. So 11% of the ordinary test was memorised maths, which lifts every model's level and shrinks differences. (data_p15u.pt, the older unseen set, is worse: 58 of 80 prompts are in training now, so it cannot be used as a second test.) Built data_p16uc.pt (the other 71) and made it the default of evalout/score_chat.py (env CHAT_DATA to override; the training-end FITNESS line in stream.py still uses the 80, so those numbers keep the leak, comparable only with each other).
First clean scores (4 reps, one call, paired error against nUm1): nUm1 .901, nUq1 .817 (-.085 +-.053), nUs1 .845 (-.056 +-.035). The dose 'cost' on the clean set is larger than on the leaky set (-.05 / -.06 / -.08 vs -.03..-.05) but still only about 1.6 sigma each: the same conclusion as Check 81, with a bigger effect size and a bigger error. Next: a larger clean ordinary test (more fresh phrasings) is the real fix; it needs Piper TTS builds (CPU) and a leak check against ALL training prompts, not built yet.

## Check 83 (2026-12-16 12:00): dose-then-plain INSIDE one run (nUa2) - mostly loses the gain; drop it as built
scorecard_1216c (ordinary on the clean 71-prompt test, 8 reps), paired vs the plain-round control nUn1 (seed 1, .920 / .898 / .887 / .840 / .854): nUs1 (dose 150 min) +.029 +-.009 / +.033 +-.009 / +.022 +-.014, changed .860; nUv1 (dose round, then plain round, 300 min) +.013 +-.009 / +.023 +-.010 / +.018 +-.014, changed .871; nUa2 (dose for 75 min, then plain mix 75 min, one 150-min run) +.006 +-.009 / +.011 +-.010 / +.002 +-.013, changed .831 (below the control). nUa2 keeps about a quarter of nUs1's gain: half the minutes at the strong dose give about half the effect, and the learning rate has already cooled (cosine decay) when the dose half is over; the plain half then pulls back. Not worth the saving: the two-round schedule (nUv1) stays the better one per dose. Option not yet tried: switch late (0.75) so the dose gets most of the run. Not queued: the queue is full and nUs1/nUv1 already cover the line.
Ordinary (clean test): nUn1 .854, nUs1 .849, nUa2 .854, nUv1 .882: all within the paired error (+-.03-.05); on the clean set the 'dose cost' vs nUn1 is not visible at all (nUs1 -.005 +-.046). Earlier 'cost' came from nUm1 (.901) as the base, i.e. nUm1 may simply have been a lucky ordinary score. Conclusion: the ordinary column cannot support any claim about dose cost until a bigger clean test exists; the memory columns are the evidence.

## Check 84 (2026-12-16 12:45): a BIGGER clean ordinary test (data_p16v.pt, 320 fresh phrasings) - the dose does NOT cost ordinary skill; dose-then-plain is best on both
Built chat_synth16v.py + data_p16v.pt: 320 phrasings of the v16 world from seeds 99..95, with every prompt (normalised) that appears in ANY training data set or in data_p16u removed; rendered with Piper, one voice (v0, same style as p16u). It is now the default of evalout/score_chat.py (3 reps, 960 answers per model; the 80-set stays in the training-end FITNESS line). Absolute level is much lower than on the old 80-set: exact ~.65 (the old set read .85-.90), i.e. real generalisation to fresh wordings is about two thirds, and the old test flattered every model.
Paired vs nUm1 (.647), one call: nUn1 (plain rounds) .667 (+.020 +-.016); dose only: nUq1 .634 (-.013 +-.014), nUs1 .648 (+.001 +-.015), nUu1 .639 (-.008 +-.015); dose then plain: nUv1 .687 (+.040 +-.016), nUw1 .670 (+.023 +-.014). So (1) the dose alone costs NOTHING measurable on ordinary questions (the 'cost' of Checks 72/76/78/81 came from the small leaky test and from nUm1's lucky score on it); (2) a plain round after the dose ADDS ordinary skill on both seeds (nUs1 -> nUv1 +.039, nUu1 -> nUw1 +.031); (3) with the memory columns (nUv1 +.013/+.023/+.018 over nUn1, nUw1 +.03/+.04/+.02 on seed 2, Check 78) dose-then-plain is the best line on every test, replicated on two seeds. DECISION: CHAT_ME now points at nUv1 (best ordinary + memory +.02 over plain rounds); nUs1/nUu1 keep the most memory (+.03..+.04) and are the alternative for memory-only questions.
Next: the second cycle (z9a/b, from nUv1) and its control (z9c) now read on this test; also re-score older headline models (nUp1 etc.) only if needed.

## Check 85 (2026-12-16 13:15): CORRECTION of Check 84 - the big ordinary test was mis-scored on the sums; re-running
The 320-phrasing test (data_p16v.pt) was scored with cot_map_t4y.json, which has no entries for its prompts, so the model's counting-aloud answers to sums ('nine minus six eight five ... three') were judged against the bare number and failed (sums scored .04, n=112): the 'level ~.65' and every paired difference in Check 84 are WRONG. With the map extended to the new prompts (cot_map_t4yv.json: the old 20,197 entries unchanged + 68 new ones, built by build_cot_map.py --format tally4, identical to the old map on the 21 shared prompts) nUv1 scores .906 on the 320 phrasings (2 reps), in line with the old 80-set. Per kind (wrong-map run): which-is-bigger .98, colour .96, names .69->.79, letters in a word .50 (n=6), greetings/polite .61->.80; spelling and 'repeat after me' words are the real misses (wanted 'brush', said 'brosh'; 'r e d' said 'r i d').
Re-running the seven-model comparison (score_chat_big2.log, ~35 min). CHAT_ME was moved to nUv1 on the wrong numbers in Check 84: it stays there only if the re-run confirms (nUv1 best or level on the ordinary test, memory columns unchanged).
Lesson: any new test set needs its maths prompts in the counting-aloud map before it is scored; I now check the per-kind table (evalout/probe_ordinary_kinds.py) for an implausible kind before believing a total.

## Check 86 (2026-12-16 14:15): the corrected big ordinary test (320 fresh phrasings, sums scored right) confirms the direction of Check 84, with smaller sizes
score_chat_big2.log, 3 reps, one call, paired vs nUm1 (.877): nUn1 (plain rounds) .895 (+.018 +-.016); dose only: nUq1 .880 (+.003 +-.013), nUs1 .867 (-.010 +-.014), nUu1 .870 (-.007 +-.016); dose then plain: nUv1 .910 (+.033 +-.016), nUw1 .897 (+.020 +-.015). Level .87-.91 on fresh wordings (same as the old set, so Check 84's '.65' was only the scoring bug). Reading: (1) dose alone: no cost beyond the error (-.010, -.007; +.003); (2) the plain round after a dose adds +.03 on seed 1 (nUs1 -> nUv1 +.043) and +.027 on seed 2 (nUu1 -> nUw1); (3) nUv1 is the best on this test and nUw1 matches the plain-only control: so the ordinary skill after dose-then-plain is as good as or better than plain rounds only, with +.02..+.04 more memory. CHAT_ME stays nUv1 (decision of Check 84 stands). Errors are +-.015 each, so only nUv1 (2.1 sigma) stands out on its own.
Still to read: the second cycle (nUx1 -> nUy1, plain control nUz1) when z9b/z9c finish (~15:47 / ~18:20); then 11c7/11c8b (keep vs keepimp, seed 1), 11d, 12d.

## Check 87 (2026-12-16 15:12): where nUv1 still fails on fresh ordinary questions (evalout/probe_ordinary_kinds.py, 320 phrasings x 3 = 960 answers, exact .908)
By kind: sums/differences .994 (168), which-is-bigger/smaller .985 (273), colour .952 (42), other .858 (225), animal sound .857 (42), about the model .833 (6), my name .833 (72), greeting/polite .798 (99), number/day after-before .750 (24), letters in a word .444 (9).
What the misses are: (1) SPELLING by ear: names and rarer words come back misspelt ('amy' -> 'ane', 'quinn' -> 'qinn', 'salt' -> 'sult', 'brush' -> 'brosh', 'fish' -> 'f i s e'): the ear's sound-to-letter limit again (Check 66), the biggest block (names, greetings with names, 'say X', spell, other). (2) Reasoning slips on rare questions: 'how many letters are in ant' -> 'four', 'what comes before four' -> 'four', 'what day is before sunday' -> 'sunday', yes/no on 'is a horse an animal' -> 'no'. The counting-aloud sums are solved (.994) and comparison questions too (.985): the model does well exactly where a worked-out procedure exists.
Direction (not built): more DIFFERENT names and words heard (the same dose-then-plain schedule, but a word/name bank with fresh renderings), plus a counting-aloud style procedure for 'before' and letters-in-a-word (the same trick that fixed sums). Both are data work, each needs a leak check against the new test; the ear one is the bigger prize (about 40% of the misses).

## Check 88 (2026-12-16 17:10): the second dose-then-plain cycle (nUy1) - a small extra memory gain, no ordinary gain; the control (nUz1) is still to come
scorecard_1216d (corrected big ordinary test, 3 reps), paired vs nUv1 (cycle 1: .929 / .922 / .907 / changed .876 / ordinary .910). nUx1 (cycle-2 dose half, seed 3): one +.032 (+-.008), two +.027 (+-.008), four +.022 (+-.013), changed .887, ordinary .874 (-.037 +-.015). nUy1 (cycle-2 plain half): one +.014 (+-.008), two +.006 (+-.009), four +.009 (+-.012), changed .893 (+.017), ordinary .884 (-.026 +-.014). nUn1 (plain rounds only, from nUm1): -.009 / -.028 / -.022, ordinary .895.
Reading: a second cycle adds only about +.01 to memory on top of cycle 1 (1-1.7 sigma) and its ordinary score is a little below nUv1 (.884 vs .910; but nUw1 .897 and nUn1 .895 show nUv1's .910 may be the lucky one: seed spread of the ordinary test is about +-.015). Diminishing returns again: cycle 1 gave +.02..+.04, cycle 2 about +.01. The fair control for cycle 2 is nUz1 = nUn1 + one more plain round with the same seed 3 (z9c, ends ~18:20): cycle 2 only counts as better if nUy1 beats nUz1 by more than its error. CHAT_ME stays nUv1.
Where this leaves the memory-practice line: roughly saturated at about .93-.96 on one/two facts; more dose cycles buy little. The open weaknesses are spelling by ear (new words, names) and the old two-fact choice. The next run proposal is therefore data breadth (a names/words bank), not another cycle.

## Check 89 (2026-12-16 17:25): CORRECTION of the 'more names/words' direction in Check 87 - the test names are already practised
Checked the training data: all 20 names in the big ordinary test ('i am X', 'call me X', 'my name is X') are in the training world and each is heard about 35-52 times (median over the 66 training names 44, min 18), yet 'my name' questions score only .83 and the errors are things like 'amy' -> 'ane', 'quinn' -> 'qinn', 'hank' -> 'hank' -> 'hnk'. So breadth of NEW names is not what is missing; the ear still mishears short, practised names about one time in six. The two levers left: (a) more acoustic variety per name (more renderings: p17r has 2 per phrasing, v0-v2), (b) a better ear (hearing head / hear_area capacity or a longer ear-only warm-up; Check 66 showed the ear's own letters are poorer than the speech area's). Brand-new words are a separate case (Check 66: 5/24). Not built; an 'ear drill' queue item would be: a round with only name/word renderings (many voices), judged on the name kinds of probe_ordinary_kinds.py (nUv1: names .833, greetings .798, animal sounds .857) against nUv1 plus a plain round as the control.

## Check 90 (2026-12-16 18:10): NAME COLLISION - nUn1 and nUv1 were model names used twice
Today's runs reused two model names that older (dropped) experiments had already used: out/nUn1.pt (older: 11c5_update_newness) and out/nUv1.pt (older: 11c5c_vocab, 'nUp1 + 1198 words', DROPPED in Check 49-ish). The old files were overwritten on the laptop and in pilot\; the sizes were the same so nothing broke, and both old models were dropped experiments, so no result of today is affected. But BRAIN.md Checks 40-49 mention 'nUv1' = the VOCAB model and Checks 76-90 'nUv1' = nUs1 + plain round (the current best), and 'nUn1' likewise. Read an older mention of nUv1/nUn1 as the old experiment; since 2026-12-16 04:58 they mean the new ones. All other names of today (nUq1, nUr1, nUs1, nUt1, nUu1, nUw1, nUx1, nUy1, nUz1, nUa2) were checked on the laptop (queue, done, failed, held): single use. Rule from now on: before naming a run, grep done/failed/held/queue --out values for the name.

## Check 91 (2026-12-16 19:30): cycle 2 beats its plain-only control; a third cycle queued
scorecard_1216e (ordinary: corrected big test, 3 reps), paired vs the plain-only control nUz1 (nUn1 + one more plain round, seed 3: .928 / .900 / .893 / changed .862 / ordinary .887): nUy1 (cycle 2: nUv1 -> strong dose nUx1 -> plain round, seed 3) one +.016 (+-.009), two +.028 (+-.010), four +.022 (+-.013), changed .893 (+.031), ordinary .884 (-.002 +-.015). nUv1 (cycle 1, seed 1) vs nUz1: +.006 / +.021 / +.011, changed +.009, ordinary +.024 (+-.018). nUn1: -.008 / -.006 / -.009.
Verdict: dose-then-plain beats plain-only at depth 2 on all memory tests (two facts 2.8 sigma, the others 1.7-1.8) with ordinary level: KEEP the schedule; it is slow, about +.01-.03 per cycle. CHAT_ME stays nUv1 (nUy1 has +.006..+.014 more memory and the changed fact .893 vs .871 but its ordinary is .884 vs .910; differences of 1-1.7 sigma, a toss-up; I do not flip on that).
Queued (laptop, ahead of the old 11c8b/11d/12d, seed 4; names checked unique): z12a_dose_cycle3 (nUy1 -> nUb3, strong dose), z12b_plain_cycle3 (nUb3 -> nUc3, plain), z12c_plain_ctl3 (nUz1 -> nUd3, plain-only control). Queue now: 11c7 (running, ends ~20:55), z12a, z12b, z12c (to ~04:35 Thu), 11c8b (~07:10), 11d (~09:45), 12d (~12:20): lasts past midday tomorrow. Judge: nUc3 vs nUd3 (does a third cycle still beat plain-only?).

## Check 92 (2026-12-16 21:08): uniform keep at matched step count closes the gap to selective keep
11c7_keep_s1 (uniform keep 1e-4, seed 1) finished 20:56: end tests FITNESS .917, recall .853, mathh2 .674 after 32,975 steps. 11c8_keepimp (selective, seed 0, 32,525 steps): .931 / .840 / .677. 11c_akeep (uniform, seed 0, only 23,600 steps): .877 / .820 / .652. At the same number of steps the two keep forms are within a hair (ordinary +.014, recall -.013, maths +.003 for selective; one run each, ordinary test is the leaky 80-set): the +.054 ordinary of Check 80 was mostly 38% more training. No sign that selective keep is worth it; the seed-1 selective run (11c8b) is still queued near the end and will confirm or not. Lesson: compare runs at equal STEPS, not equal minutes, whenever the laptop's speed differs (its speed changed by 40% between days).
z12a_dose_cycle3 started 20:56.

## Check 93 (2026-12-17 05:25): the USER'S TEST of nUv1 - colours generalise; relations, plurals, times, new two-word things and small talk do not
User (2026-12-16 ~23:00, after the internet went off): 'pretty good at colors ... not good at much more logic ... train it more generally than you are now ... DONT train them from scratch ... if you can't use previous ones in newer training, that is a problem that needs to be fixed'. Their transcript: Hello -> 'hey nice to hear you'; how's your day going -> 'good agoying'; 'triangular prism is red' -> 'the trien dearp is reprismes red' (colour right, words garbled); 'I am wearing a T-shirt. What am I wearing?' -> 'nine'; one plus one right; 'What is 2*2?' -> 'yes'; 'Is two times two four?' -> 'no'; 'My shoes are red' -> 'your shoe is arred'.
Reading: every miss is a form that was never practised (other relations than colour/name/like/have, plurals, times, yes/no on a told fact, contractions in small talk) plus spelling new words by ear. The practice world was narrow; the dose work only made the same forms firmer.
Built: build_gen.py (13,410 one-breath sentences + 3,500 two-turn conversations: what am I / is X doing with 13 verbs, plurals, yes/no checks of told facts, times up to 5x5, small talk; words NEVER practised held out for the exam) and evalout/general_exam.py (six skills x 8-16 items through chat_fast, plus their own ten lines). Files are named data_und_gen.pt so the answer classes do not change: every run keeps starting from the previous best model (all queued jobs have --init; none from scratch).
Also (their request 'you can give it spell correct'): spell.py, display only in chat_fast (--nospell turns it off). Measured on nUv1's 640 ordinary answers: .898 -> .905 (4 fixed, 0 broken); on badly garbled words it only produces a different wrong word. Typed '2*2' is now read aloud as '2 times 2'.

## Check 94 (2026-12-17 05:55): general-skills baseline, and the general rounds are running
evalout/general_exam.py on nUv1 (words never practised): colour of a new word exact 3/16 but the colour right 16/16; 'what am I doing' 0/16; plural 0/16; yes/no 6/16; times 4/16; small talk 3/8; total exact 16/88, gist 33/88. This is the number the general rounds must move.
Queued and started 05:49 (all from existing models, none from scratch; dose recipe recall 30% / two facts 80%): z13a_general (nUv1 -> nGa1, data2 += data_und_gen.pt twice, --recall data_recall_gen.pt; about a quarter of the practice is the new forms), z13b_general_ctl (nUv1 -> nGc1, same seed and recipe without the new data: what the round costs or gains on memory and ordinary), z13c_general2 (nGa1 -> nGa2, a second round). Judge: general_exam nGa1 vs nUv1 and nGc1, plus the scorecard so colours/memory/ordinary do not fall.
Laptop: idle it cooled to 62 C / 3.9 GHz; under load now 87 C / 3.6 GHz (yesterday evening it fell to 800 MHz at 92-93 C, halving the steps of z12a-c). Keep the vents clear.

## Check 95 (2026-12-17 06:55): third cycle scored - AND A CORRECTION: my cycle 'controls' had half the training
scorecard_1217a: nUc3 (third cycle) vs nUd3 (plain-only): one +.023, two +.033, four +.044, changed .889 vs .853, ordinary .896 vs .868. nUc3 vs nUv1: memory +.02..+.03, ordinary -.015.
CORRECTION: counting rounds from nUm1, nUv1 = 2 rounds (dose, plain), nUy1 = 4, nUc3 = 6, but the 'plain-only controls' nUn1 = 1, nUz1 = 2, nUd3 = 3. Every 'beats its plain control' claim of Checks 76, 88, 91 (and this one) compared TWICE the training with the control: the control was built wrongly (one plain round per cycle instead of two). The fair comparisons that exist: equal rounds, nUv1 (dose+plain) vs nUz1 (plain+plain), scorecard_1216e: one +.006, two +.021, four +.011, changed +.009, ordinary +.024; and nUv1 (2 rounds) still beats nUd3 (3 plain rounds): +.002 / +.016 / +.016, ordinary +.043. So the dose schedule is still better than plain rounds, but by about +.01..+.02, NOT the +.02..+.04 I reported; most of the later cycles' 'gain' is simply more training.
(The dose-alone tests of Checks 67-74 were fair: one round against one round.) Rule from now: a control must have the same number of rounds (steps) as the arm.

## Check 96 (2026-12-17 07:15): nUc3 exams - chat model moves to nUc3; general skills unchanged by dose rounds
chat_exam nUc3 135/160 (nUv1 130, nUs1 137); general_exam nUc3 17/88 exact, gist 31 (nUv1 16 / 33): 'what am I doing' 0/16, plurals 0/16, times 2/16, colour of new words gist 15/16. Six rounds of memory practice did nothing for the forms in the user's test, as expected: they were never practised. z13a_general is the test of that (it73 min: 7,375 steps, laptop at 800 MHz, so only ~15k steps in its 150 min).

## Check 97 (2026-12-17 08:05): why training runs at half speed - the laptop is at its thermal limit
Read-only look: CPU package 100 C (TCPU 98, acpitz 99), 12,912 core / 31,157 package thermal-throttle events, CPU clocks pinned at 800 MHz, GPU thermally slowed (210 MHz, 18 W at the moment of reading, reason 0x20), mains power connected. The training process uses under ONE core (83%), so this is not load from our code: the cooling cannot remove even a modest load (fan stopped or blocked, or vents covered; no fan sensor is readable). Idle it cools to 62 C / 3.9 GHz. Effect: ~100 steps/min instead of ~220; z13a will have ~15k steps, not ~33k. Needs a person at the laptop. The running job is untouched.

---

## Experiments

| # | Brain feature | Change | Runs | Judge on | Result |
|---|---|---|---|---|---|
| 1 | Learning by predicting | `--predict_w 0.1`: the hearing area guesses the sound 60 and 160 ms ahead (hear_area.py) | 450611_XXa_predict (nBp*) vs 450611_XXb_control (nBc*), both from nTr5, ~2.5 h each, 8 rounds | unfamiliar-word tests (und_far*, und_say), hear-ctc | started 2026-12-10 ~20:50; needs at least 3 rounds. Round 1 (predict/control): unfamiliar words farcol .12/.10, farwho .16/.16, farme .18/.14, say .34/.30; familiar col .975/.98, who .86/.875, yes-no .84/.87. Slightly ahead on new words, slightly behind on known ones: too small to call. Two-round averages (predict/control): farcol .12/.08, farwho .15/.12, farme .155/.16, say .37/.32, but yes-no .83/.87, chat .88/.90. Leaning: helps new words, costs a little on known ones. (Note 2026-12-11: 222 of the 300 'far' words were practised alone in data_und_words, in both arms) |
| 2 | Hippocampus | `--recall_mem`: look back into earlier turns (listen_mem.py); both arms get 15% two-turn practice (data_recall.pt) | 450611_XXc_memory (nRm*) vs 450611_XXd_nomemory (nRp*), both from nBc3, 6 rounds, start ~12:05 on 12-11 | the RECALL line at the end of each log; the other tests must not drop | **WORKS, growing**: RECALL exact rounds 1-4: .080 / .153 / .220 / .273 (no-memory control .053 / .067 / .060), match .747-.806 vs .731-.738. Cost: chat .86-.88 vs .90-.91, maths .75-.77 vs .79-.81. Keep; rounds 10-13 compare 15% vs 30% memory practice |
| 3 | Bigger hearing area (3x640, trained with next-sound on Kaggle) | graft into nBc3 (evalout/graft_big.py), --area_h 640 --area_l 3 | 450611_04e_bigarea (nBg1) vs 04d | hear-ctc and far-word tests | round 1: hearing loss .153 vs .202, tests equal; no more rounds queued |

### Idea from the user, 2026-12-11 21:10: emotions as a training signal (reward, valence, arousal)
The brain has this: dopamine carries reward-prediction error (learn more when the outcome was better or worse than expected); noradrenaline / the amygdala carry arousal (surprise or importance turns learning up and makes the hippocampus store the moment more strongly); valence says toward / away.
Fits our rules: "neurons change during use", trial-and-error learning as a goal, and it links straight to the recall memory (store more strongly what was surprising or mattered).
Cheap first versions, not built yet: (1) arousal = how wrong the model's own prediction was (next-sound or letter error): scales the learning rate per moment and the memory write strength; (2) valence = a heard "good" / "no" from the user as sound after its answer, giving reward-weighted learning on that answer (the trial-and-error loop in project_chatctm_continuous_vision); (3) test it first in the miniature (recall_isolated.py) where an answer takes minutes.
Honest limit: reward-weighted learning is well proven; whether a separate "emotion" state beats plain loss weighting on this model is unknown, so every version needs the same-size control.
User, 2026-12-11 21:20: evolve the reward system itself - an OUTER loop that favours models whose "dopamine" is high when the task gets done, so the inner learner comes to WANT to complete it (as evolution tuned ours).
Notes: (1) we already have the pieces: fitness_eval + perturb + evolve.py are a genetic outer loop (fitness = free-running answers right); (2) inner loop = reward-prediction error (a value guess of "will I be right?") that scales learning and memory writing, plus "want" = keep trying (retry the answer) until the heard verdict is good; (3) DANGER, wireheading: if the model computes its own dopamine it learns to pump the number, not do the task (the brain is protected only because evolution tied it to outside outcomes). So the reward must come from OUTSIDE the model (a checker or the user's heard "good"/"no"), and the outer loop tunes only how strongly that signal drives learning (gain, baseline, how long it keeps trying); (4) test: miniature first, same-size control with a fixed gain.

### Miniature test bed (recall_isolated.py), 2026-12-11 21:30 - answers in 20 minutes instead of 150
Made-up spoken names, "my name is X" ... "what is my name" -> "your name is X", free-running, 200 UNSEEN names, 700 steps each:
none (no memory) whole answer exact **.00** (it guesses a name, e.g. "teka"); recall memory **.99**; recall memory + direct copy path **.92**.
=> the recall-memory DESIGN is sound: given clean hearing and enough practice it learns to look back and copy. The full model's weak recall after one round is a training-time / hearing / scale problem, not a design flaw. The copy path is not needed (dropped).
Next in the miniature: dopamine_mini.py = reward from a SEPARATE dopamine model teaching the name's spelling that is never shown as a target (floor / separate dopamine model / perfect-checker ceiling).

### Idea from the user, 2026-12-11 21:50 (grader limit): a separate grader caps the brain at the grader's own ability. How does evolution get dopamine without one?
Answer (Singh, Lewis & Barto, "Where do rewards come from?": the optimal reward problem): nothing in nature grades the QUALITY of an act.  Only CONSEQUENCES count (survive, reproduce), in an OUTER loop over generations.  Evolution leaves each animal a cheap, hard-wired reward function made of signals it can measure itself (hunger eased, pain, novelty, social approval, learning progress: Kaplan & Oudeyer suggest tonic dopamine may signal learning progress; phasic dopamine is a TD-like error for both novelty and primary rewards: Mirolli et al.).  That reward is only a PROXY chosen because lives that followed it did well.  So the animal can end up smarter than its reward function: the ceiling is set by the real outcomes, not by a judge.
For us (three layers):
1. OUTCOME (fitness): held-out success measured by us (exact answers on unseen tests; later the user's real reaction).  Used ONLY in the outer loop, never as step-by-step feedback.  Measured outside the model, so a model that games its own signal scores nothing and is discarded (wireheading is selected against, as in nature).
2. DOPAMINE = a small network over the brain's OWN internal signals, not over a judgement of the answer: (a) did I say what my ear + memory say I heard (agreement of my letters with the ear's posterior at the place the memory looks at: needs no truth, no teacher); (b) agreement of two tries; (c) prediction error / surprise of the next sound; (d) learning progress (is my error falling?); (e) heard reactions (the user's "good"/"no" as sound).  Its weights are EVOLVED against layer 1, not trained to imitate a grader.
3. INNER learning: reward-prediction error x update (gain), "want" = keep trying.
Plan, miniature first (dopamine_mini.py / recall_isolated.py): (i) arm "self-signal": reward only (a), compare with floor (no reward) and ceiling (truth checker) already running; (ii) a mix of (a)+(b)+(c) with weights found by a simple evolution strategy against held-out exact names; (iii) add a HACKABLE signal (e.g. "say many letters" or "be confident") and check the outer loop learns to give it zero weight.  Only if (i)-(iii) work, port to the full model.
Sources: https://web.eecs.umich.edu/~baveja/Papers/IMRLIEEETAMDFinal.pdf , https://www.ece.uvic.ca/~bctill/papers/ememcog/Singh_etal_2010.pdf , https://arxiv.org/pdf/1912.05500 (learned intrinsic rewards), https://pmc.ncbi.nlm.nih.gov/articles/PMC10471312 , https://cs.swarthmore.edu/~meeden/DevelopmentalRobotics/Mirolli2013.pdf
| 4 | Prefrontal control of retrieval | `--recall_gate`: speech area can shut recall off (listen_mem.py) | 450611_09cg,11g..13g (nRg*) vs 09c,11c..13c (nRm*) | ordinary tasks recover without losing RECALL | **KEEP** (1 run): RECALL .413 vs .300; big test +.060 +- .019; replicate queued |
Miniature result 2026-12-12 11:34 (400 steps of trial and error, name spelling never taught): name letters right - perfect checker .05, separate dopamine model .05, OWN-SIGNAL reward (does what I say match what my ear+memory heard) .13; whole names still 0. One run each; floor and repeats running.
| 6 | Songbird dopamine (performance prediction error) | `dopamine_mini.py --tries 4` | tries 4 vs tries 1, two seeds, same steps | more name letters right for the same compute | **DROP**: tries=4 oracle .05/.06, own-signal .05/.06; tries=1 oracle .05/.05, own-signal .13/.10 (400 steps, two seeds).  Worse for own-signal, no gain for oracle; reason not established |
| 11 | Recall reinstates the original pattern | `--recall_wide`: several-head recall through the within-turn keys/values | 450611_09cw (nRw1) vs 09c (nRm6); Kaggle full-wide2 (nKw5 vs nKm5) | names and animals up (score_recall.py by kind) | **KEEP**: laptop .567 vs .300, big test .658 vs .467, Kaggle .513 vs .353 |
| 16 | Many episodes, cue picks one | `--recall_multi 0.6` | 450611_10a (nRl1) vs 10b (nRg2), from nRg1 | two-fact recall up (score_multi.py) | undecided: .379 vs .319, one fact down; control spoiled; re-testing (11c/11d, Kaggle full-multi) |
| 17 | Arousal (noradrenaline) | surprise-weighted learning | arousal_mini.py, W 0 / 1 / 1 shared-out | exact on unseen names | **DROP**: .725 / .29 / .715 (one seed) |
| 18 | Hippocampal index (whole-episode cue) | store entries also keyed by their sentence's pattern | episode_mini.py frame vs episode | two-fact exact, value-first | miniature not reliable, but **full model WORKS**: two facts .633 vs .501, four facts .52 vs .42 (one run per arm) |
| 21 | CA3-like overlap (built-in sentence matching) | `--recall_match` | episode_mini.py match vs frame; Kaggle full-match; laptop 11d vs 11c | two-fact recall up (score_multi.py), one fact not down | miniature **WORKS** 3 of 3 seeds (1.00 vs .74); full model running |

Correction 2026-12-13 (dopamine miniature): names alternate consonant (18) and vowel (5), so guessing letters that fit the pattern scores about 12%.  Own-signal .13/.10 at 400 steps is therefore NOT evidence of learning the name; only the 1200-step run (.18, one run) and the perfect checker (.28) are above it.

User, 2026-12-13 ~09:40: "continue trying at it. I think that you really need emotions to work well, or at least a fear of loss."
FEAR OF LOSS (running): dopamine_mini.py --lam 3 = a worse-than-usual outcome teaches 3x as strongly as a better one (brain: amygdala, dopamine dips).  Arms, 1200 steps, perfect checker, seeds 0 and 1: even (control) | fear | loud (--gain 2: everything counts double, controls for sheer size).  Fear must beat BOTH and the ~12% pattern-guessing level.  If it does: try it on the own-signal reward, then in the full model.

## Check 23 - 2026-12-13 10:10 (focus: how the brain learns from loss)

Basal ganglia: dopamine BURSTS strengthen a "Go" pathway (do this again), DIPS strengthen a separate "NoGo" pathway (do not do this) - Frank, Seeberger & O'Reilly 2004 "By carrot or by stick" (https://typeset.io/pdf/by-carrot-or-by-stick-cognitive-reinforcement-learning-in-1wksx945nz.pdf ); Collins & Frank 2014, OpAL (https://ski.clps.brown.edu/papers/CollinsFrank_OpAL_psyrev.pdf ).  Learning from losses is the more debated half.
Difference from ours: one set of weights learns both, so a loss pushes on the same weights that hold what it knows.  Our fear test (--lam) only makes losses louder.
Next variant (after the fear test): a separate small NoGo head, trained only by worse-than-usual outcomes, that subtracts from the mouth's letter scores - avoidance without unlearning.  Compare with --lam and even, same seeds.


2026-12-13 11:10 - fear test seed 0 (perfect checker, 1200 steps, name letters): even .25 | fear (losses x3) .23 | loud (all x2) .23 - NO GAIN (one seed; seed 1 running).  Built dopamine_mini.py --nogo (separate 'do not say that' head, learnt only from losses, 5x rate; not yet run): compare with 'even' on the same seeds.
| 23 | Fear of loss (losses weigh more) | `dopamine_mini.py --lam 3` | vs even and vs --gain 2, seeds 0 and 1, 1200 steps | name letters right above both controls | **DROP**: fear .23/.22, even .25/.27, loud .23/.25 |
| 24 | Fear of loss as a separate 'do not say that' head (NoGo) | `dopamine_mini.py --nogo` | vs even, seeds 0 and 1, 1200 steps | name letters right above even | **DROP** as built: .25/.18 vs .25/.27 |

Next fear version (idea, not built): fear of losing WHAT IT ALREADY KNOWS - later training rounds are punished for changing answers the earlier model had right (keep a frozen copy, compare).  Aimed at the real problem of check 24 (rounds making the model worse).
| 25 | Pull old connections back toward the start of the round | `--keep 1e-4` (nSk1) | 11b, same start | ordinary/maths not below start, memory not worse than 11b | **KEEP**: ordinary .877 vs .833, memory .829 vs .824 (one run each) |
| 26 | Sense of newness in recall memory | `--recall_recency --recall_update .25` (nUn1) | 11c4 practice without it, 11c2 without either | changed facts: newer value said; other memory not worse | queued (laptop 11c4/11c5) |
| 27 | Selective keep (important connections held more) | `--keep 1e-4 --keep_imp 500` (nSi1) | 11c uniform keep (nSk1) and 11b | ordinary/maths not below uniform, memory above | queued (laptop 11c8) |
| 28 | One-breath fact+question, real words (und4) | `--data2 ...,data_und4.pt,data_und4.pt` (nTe3) | 11c3a (nTe2), same start | und_one and und_onenew up, ordinary not down | queued (laptop 11c3b) |
