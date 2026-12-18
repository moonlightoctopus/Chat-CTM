# Chat with the newest model (hears the realistic Piper voice)

```powershell
cd C:\Users\neilb\repo\AIs\ChatCTM
python chat.py ctm_final.pt data_toy.pt --backend piper
```
Type text; it is spoken to the network with the one Piper voice (en_US-lessac-medium); the network hears only the sound and answers in text.
`python chat_check.py ctm_final.pt` runs ten typical prompts.

## Honest state (updated 2026-11-25 19:50)
- `ctm_final.pt` = run `hc11`: hears the Piper voice (inner speech), answers in a 300-exchange world with short replies (chat_synth13), trained on all three speaking speeds after the alignment fix.
- Whole closed world (`python closed_eval.py ctm_final.pt`, exact reply from the spoken prompt): normal speed 148/300, slow 138/300, fast 116/300.
- Scripted test (`python chat_check.py ctm_final.pt`): Hi->hello, How are you->i am fine, after nine->ten, bigger four/seven->seven, six odd/even->even (5/10);
  misses: your name ('i am ntt...'), two plus three ('sevet'), spell cat, say hello, good night.
- Toy `ctm_cur.pt` on the same ten (its own voice): 5/10 (greetings right, number questions wrong).  So: about level with the toy on these ten, in a world ~6x larger.
- Prompts outside its 300-exchange world: still poor.

## The ALWAYS-ON model (runs continuously; 2026-11-27)
```
cd C:\Users\neilb\repo\AIs\ChatCTM
python live.py pilot\st_best.pt
```
It runs non-stop (100 moments a second) whether or not you type.  Type a line + Enter: it is spoken (Piper voice) into its ear mid-stream; whatever it
says is printed as it says it (letters appear one at a time).  `--spont 0.03` adds spontaneous firing.  Ctrl+C stops it.
- `st_best.pt` (2026-11-29) = 3-D cellular automaton 12x12x12 cells x 12 signals, spontaneous firing 0.03, trained from scratch on 8 renderings per sentence
  (Kaggle 8 h) then 4 h more on the laptop (c12b).  Fresh speech it never heard: 81-84% letter match.  `python stream_check.py pilot\st_best.pt`, fresh speech,
  one running stream - 10 of 18 exactly right, the rest close:
  Hi->hello, How are you->i am fine, What is your name->i am ctme, two plus three->fsive, after nine->ten, bigger four/seven->seven, six odd/even->even,
  Spell cat->c a t, Say hello->helo, sky->blue, capital of France->paris, cow->mo, opposite of hot->srii (wrong), day after Monday->tuesday,
  I am tired->you should getee somoe, My name is Anna->nice to met you an, Thank you->you are welcome, Good night->slep wel.
- `st_big.pt` = the same brain grown onto the 661-exchange world (Kaggle 8 h; 93% letter match on fresh renderings in training): knows more (legs, months,
  minus, more opposites...) but spells a little worse on the 18 test questions.  `python live.py pilot\st_big.pt`
- Earlier 'bests' (st6, s3d2) only worked on the exact recordings they trained on; on fresh speech they answered nonsense.
- It only knows the 300 exchanges of chat_synth13 (greetings, how are you, names, animals, colours, capitals, opposites, days, small numbers, spell, say).

## Newest always-on model: the PIPES / valves brain (2026-12-01)
```
cd C:\Users\neilb\repo\AIs\ChatCTM
python live.py pilot\pipes4_final.pt
```
`pipes4_final.pt` (= run 411, laptop, 7 h, 8x8x8x12 cells, 6 valve layers) answers fresh hand-typed wordings better than the grid's best unseen-wording model:
hello->"hello to you too", say the word four->"four", good morning->"good day to help", what is two plus two->"fourteen" (wrong), what is your name->"hello to you too" (wrong), how are you today->(wrong), are you a robot->(wrong). Check: `python stream_check.py pilot\pipes4_final.pt "hello" ...`

## FAST chat (2026-12-01) - use this one
```
cd C:\Users\neilb\repo\AIs\ChatCTM
python chat_fast.py pilot\pipes4_final.pt              # on-demand: computes only while it answers
python chat_fast.py pilot\pipes4_final.pt --alwayson   # always-on: keeps running between questions
```
With `--alwayson` the brain RUNS CONSTANTLY (100 moments a second in a background loop, room noise in its ear, spontaneous firing on) whether or not you type; if it says something on its own it appears as `ctm (unprompted)> ...` (at idle it sometimes babbles letters - that is the spontaneous firing).  A window opens: the conversation is the big pane on top and you type in the SEPARATE box at the bottom (`--cli` = plain terminal instead).  Type a line, Enter -> the answer in about 0.6-0.9 s; you can send the next question straight away (they queue).  `:status` shows how long it has been running and its moments per second.  (Empty line quits.)  Works with every always-on model (`pilot\st_best.pt` = the grid; also stride models).  Env knobs: CHAT_GAP (quiet moments before a question, 60), CHAT_AFTER (settling moments after a reply, 100), CHAT_STOP (quiet moments that end a reply, 20), CHAT_THREADS.
How it is fast: Piper stays loaded in a helper process (voice 0.1 s instead of ~4 s), the question is run through the brain in ONE parallel pass (it is known in advance), only the reply runs moment by moment, and it stops when the reply ends.
`live.py` is still the continuous version (runs in real time even when you type nothing).

## NEWEST (2026-12-02 05:00): the fixed-reply world model
```
python chat_fast.py pilot\lap_control.pt --alwayson
```
`lap_control.pt` = the p16 world (one consistent reply per intent) + answer/kind classifiers, stride 2 (a moment = 20 ms; chat_fast handles it).  Honest check on hand-typed questions: 'Hi!' -> 'hello to you too', 'How is your day going?' -> 'i am doing wel' (right idea; the old model said 'nineteen'), 'How are you?' -> 'i am doing well thank youur your'; still wrong: 'what are you' / 'who are you' -> 'i am doing wel' (should be 'i am ctm'), 'what is your name' -> 'myoun', arithmetic ('two plus three' -> 'twelven'), 'thank you' -> 'six'.  It UNDERSTANDS unseen questions much better than before (answer classifier top-1 .49 vs .20, question kind 99%) but its speech does not yet follow; experiments on that are running.  `pilot\pipes4_final.pt` remains the old fallback.

## BEST SO FAR (2026-12-02 07:15): lap_auxfull
```
python chat_fast.py pilot\lap_auxfull.pt --alwayson
```
Same world as lap_control but the answer/kind classifiers are trained through the whole reply (the net must keep the intended answer in mind while speaking).  All 80 unseen phrasings: exact 0.138 (control 0.062), letter match 0.437; answer classifier top-1 0.48, question kind 99%.

## NEW BEST (2026-12-02 18:00): lap_replyquiet
```
python chat_fast.py pilot\lap_replyquiet.pt --alwayson
```
Same as lap_auxfull plus `--reply_quiet 5` (the stop-here / continue decisions inside a reply are weighted like letters).  240 seeded unseen exchanges: exact **0.188** (lap_auxfull 0.117), letter match 0.445; when its answer classifier is right it says that answer 28% of the time (was 16%).

## NEWEST (2026-12-03 06:40): rq24_cycle2 - tied with / slightly ahead of lap_replyquiet
```powershell
python chat_fast.py pilot\rq24_cycle2.pt --alwayson
```
All 80 unseen phrasings x3: exact 0.212 / letter match 0.443 (lap_replyquiet 0.188 / 0.445); its answer classifier is right 52% of the time before it speaks (best so far).
The exact-score lead is within run-to-run noise (about +-0.025), so treat the two as equals. It still gets most unseen wordings wrong.

## Feed it its own replies
```powershell
python chat_fast.py pilot\rq24_cycle2.pt --alwayson --feedback
```
`--feedback` feeds every reply straight back as the next prompt (purple 'fed back>' lines). `--feedback 5` stops after 5 rounds. Without a number the chain runs until it says
nothing, you type a new line (or `:stop`) in the window, or you press Ctrl+C in terminal mode (`--cli`). CHAT_FEEDBACK_PAUSE sets the pause between rounds (default 1 s).

## Word school demo (2026-12-03 13:45): say96b repeats words
```powershell
python chat_fast.py pilot\say96b.pt --alwayson
```
Type `say seven`, `say what` ... It practised 96 words (numbers 0-20 plus the commonest question words). On naturally spoken held-out recordings: 53% exact; in a 14-word chat test 7 right.
**Better on numbers (15:40): `pilot\pairs24.pt`** (24 words: numbers 0-20, is, what, i): 10 of 10 single numbers right in the chat, 89% on naturally spoken held-out recordings. Two words in a row mostly fail.
It is NOT the best at answering questions (14% on unseen wordings): use rq24_cycle2 for that.

## NEWEST BEST FOR QUESTIONS (2026-12-04 05:00): ctl_c2
```powershell
python chat_fast.py pilot\ctl_c2.pt --alwayson
```
All 80 unseen phrasings x3: exact 0.229 / letter match 0.457 (rq24_cycle2 0.212 / 0.443). Plain extra training with a luckier seed: the lead is about one noise width.

## **NEW BEST BY FAR (2026-12-05 13:00): motor256 - the model with a SPEECH AREA**
```powershell
python chat_fast.py pilot\motor256.pt --alwayson
```
All 80 unseen phrasings x3: **exact 0.412 / letter match 0.599** (previous best 0.229 / 0.457). On questions it practised it now says the right answer 62-74% of the time (was about 20%).
Ten quick chat prompts: 5 right. Sums and "which is smaller" are still weak.

## **NEWEST BEST (2026-12-05 17:50): motor256b**
```powershell
python chat_fast.py pilot\motor256b.pt --alwayson
```
All 80 unseen phrasings x3: **exact 0.492 / letter match 0.638** (motor256: 0.412; before the speech area: 0.229). On practised questions about 84%.
Strong: how-are-you, smaller, calendar, animals. Weak: subtraction (0), spelling-length questions, colours, "after".

## **NEWEST BEST (2026-12-05 19:10): mlong0**
```powershell
python chat_fast.py pilot\mlong0.pt --alwayson
```
All 80 unseen phrasings x3: **exact 0.529 / letter match 0.665**; on practised questions 97%. Still weak: subtraction, sums, word length.

## **NEWEST BEST (2026-12-05 21:15): mp17_0 - the speech-area model trained on 17 000 more wordings (p17)**
```powershell
python chat_fast.py pilot\mp17_0.pt --alwayson
```
All 80 unseen phrasings x3: **exact 0.562 / letter match 0.701** (mlong0 0.529 / 0.665); on practised questions 86%. Strong: smaller 100%, bigger 83%, opposites 80%, animals 75%.
Still weak: subtraction (14%), sums (18%), calendar/after/before (50%). More wordings keep helping; arithmetic does not generalise yet.

## **NEWEST BEST (2026-12-06 04:55): mp17_5 - five more 30-minute rounds on the p17 wordings (laptop, overnight)**
```powershell
python chat_fast.py pilot\mp17_5.pt --alwayson
```
All 80 unseen phrasings x3: **exact 0.725 / letter match 0.796** (mp17_0 0.562 / 0.701). The p17 line improved every round (.69, .69, .69, .72, .73 on the laptop's own check); the plain p16 "long" line stayed at .56-.61, so it is the wording variety, not the minutes.
Per kind (n=240): after/calendar/capital/status 100%, smaller 88%, bigger 83%, opposite 80%, animal/kind 75%, **sums 46%, subtraction 43%** (unseen WORDINGS of practised sums; never-practised combinations are still ~chance).
No leakage: none of the 80 unseen prompts occurs in p16r, p17r or p18 (checked with evalout/check_leak.py).

## **NEWEST BEST (2026-12-06 06:10): q1P1 - one hour on p17 + p18 wordings (30k phrasings), speed-flag run on the laptop**
```powershell
python chat_fast.py pilot\q1P1.pt --alwayson
```
All 80 unseen phrasings x3: **exact 0.787 / letter match 0.850** (mp17_5 0.725 / 0.796; mp17_0 0.562 / 0.701). The laptop's own check said 0.783 / 0.846.
Per kind (n=240): capital/color/before/oddeven 100%, **subtraction 86%** (was 43%), opposite 87%, smaller 88%, bigger 83%, after 83%, animal/kind 75%, sums 54%, word length 67%.
This is still memorised arithmetic (wordings of practised combinations); never-practised combinations stay at chance - that is what the show-your-work jobs (4502_C1 ...) are testing.

## **NEWEST BEST (2026-12-06 07:15): q1C3 - the model that SHOWS ITS WORK on sums, take-aways and doubles**
```powershell
python chat_fast.py pilot\q1C3.pt --alwayson
```
All 80 unseen phrasings x3: **exact 0.829 / letter match 0.873** (q1P1 0.787 / 0.850). Leaving out the 9 test prompts that also occur in its math practice: 0.808.
Arithmetic is answered as working: "what is two plus three" -> `three two four one five zero five` = (value, steps still left) ... and the answer once more at the end (the LAST word is the answer: five).
On never-practised number pairs (data_mathh.pt) it is right 24% of the time (plain model 4%, chance ~4%); on unseen wordings of practised pairs sums 85%, subtraction 95%.
Weaker than q1P1: word-length questions (28%, was 67%), capital 67%. The next jobs add more wordings (p19, p20) and a stronger number aid.

## **NEWEST BEST (2026-12-06 08:15): q2C3 - second hour of the show-your-work line (plus the p19 / p20 wordings)**
```powershell
python chat_fast.py pilot\q2C3.pt --alwayson
```
All 80 unseen phrasings x3: **exact 0.887 / letter match 0.911** (q1C3 0.829 / 0.873, q1P1 0.787 / 0.850). Sums 97%, subtraction 100%, smaller/before/after/colour/capital/calendar 100%, bigger 94%.
Still weak: word-length questions 44%, odd/even 67%, "like" 67%, animals/kinds 75%.
Never-practised number pairs (data_mathh.pt): right 28-32% of the time (plain model 4%): it now really computes some sums it has never seen, but misreads the first number of a question about half the time - the next job adds a stronger number aid.
Arithmetic answers are spoken as working: "what is seven minus four" -> `six three five two four one three zero three` (value, steps left, ... the LAST word is the answer).

## **BEST AT ARITHMETIC (2026-12-06 10:45): q1T4 - says the problem first, then works it out from what it just said**
```powershell
python chat_fast.py pilot\q1T4.pt --alwayson
```
Trained one hour with a new trick ("corrupted saying": in half of the practice questions the working has to follow a different problem it apparently said, so it cannot just recall the answer from the sound).
Never-practised number pairs: **48% right** (328 questions; the earlier models 13-27%, a plain model 4%). The 80 unseen phrasings x3: exact 0.871 / match 0.909 (q2C3 0.887 / 0.911; word-length questions now 83%, but "kind" 50%, "feel" 33%).
It answers "what is seven minus four" as `seven minus four six three five two four one three zero three` (the problem, then value / steps left ..., the LAST word is the answer).
Still wrong about half of the new pairs: it misspells or mis-hears a number about 30% of the time. The next job (stronger version) runs now.

## **BEST AT ARITHMETIC (2026-12-06 12:00): q2T4 - second hour of the "corrupted saying" training**
```powershell
python chat_fast.py pilot\q2T4.pt --alwayson
```
Never-practised number pairs (328 questions): **61% right** (plain model 4%, yesterday's counting model ~4%, 3 hours ago 27%). The 80 unseen phrasings x3: exact 0.829 / match 0.880 (q2C3 0.887 / 0.911 is a little better at everyday questions; word-length questions are unstable 33-83%).
Arithmetic answers say the problem first, then work it out from what was just said: "what is eight plus five" -> `eight plus five nine four ten three eleven two twelve one thirteen zero thirteen` (the last word is the answer).
Where it still fails: it states the problem wrongly (misspelled / mis-heard number) about 24% of the time, and about 27% of the time its working does not follow what it said.

## **NEWEST BEST OVERALL (2026-12-06 13:00): q1T4m - the "corrupted saying" line with a WIDER SPEECH AREA (512 units)**
```powershell
python chat_fast.py pilot\q1T4m.pt --alwayson
```
All 80 unseen phrasings x3: **exact 0.892 / letter match 0.925** (q2C3 0.887 / 0.911, q2T4 0.829 / 0.880). Sums 100%, smaller 88%, bigger/after/before/calendar/colour/animal/opposite/odd-even 100%; weaker: capital 67%, "like" 67%, word length 56%, "feel" 0/3.
**Never-practised number pairs (328 questions): 66% right** (plain model 4%; this morning's best 27%). It says the problem, then works it out from what it just said, and the chat window prints the answer after it:
`what is eight plus five` -> `eight plus five nine four ten three eleven two twelve one thirteen zero thirteen    => thirteen`

## **BEST AT ARITHMETIC (2026-12-06 14:05): q2T4m - wide speech area + a number aid on the speech area itself**
```powershell
python chat_fast.py pilot\q2T4m.pt --alwayson
```
Never-practised number pairs (328 questions): **77% right** (yesterday: 4%). Practised pairs in new wordings: 98%.
Everyday questions (80 unseen phrasings x3): exact 0.846 / match 0.894 (q1T4m 0.892 / 0.925 is a little better here - the two differ by about the noise of this test; word length 61%, capital 67%, "feel" 0/3 are the weak spots).
Use q2T4m for arithmetic, q1T4m if you mostly chat.

## **NEWEST BEST OVERALL (2026-12-06 20:00): nA1 - 90 more minutes at a gentler learning rate**
```powershell
python chat_fast.py pilot\nA1.pt --alwayson
```
Use this one for both chatting and arithmetic (it replaces q1T4m and q2T4m).
All 80 unseen phrasings x3: **exact 0.896 / letter match 0.914** (q1T4m 0.892 / 0.925, q2T4m 0.846 / 0.894 - the letter-match gap to q1T4m is within this test's noise).
Never-practised number pairs (328 questions, 282 with working): **final answer right 79%** (q2T4m 77%; yesterday 4%). Practised pairs in new wordings: 99%.
Weak spots: "kind" questions 50%, word length 56%, capital 67%, "like" 67%.
Quick check in the chat program, 5 of 5 right: 'what is eight plus five' => thirteen, 'what is nine minus four' => five, capital of france => paris, how are you today => i am doing well thank you, which is bigger two or nine => nine.

## **NEWEST BEST FOR CHATTING (2026-12-07 04:55): nA2**
```powershell
python chat_fast.py pilot\nA2.pt --alwayson
```
All 80 unseen phrasings x3: **exact 0.967 / letter match 0.974** (nA1 0.896 / 0.914). These are new wordings of the roughly 500 replies it has been taught - it is NOT better at things outside them
(same quick test: 'say elephant', 'tell me a joke', 'my dog is sick', 'what is three times four' are all still wrong; 'which is bigger two or nine' answered 'no').
Never-practised sums and take-aways (laptop check): 81% right.
`pilot\nU2.pt` is the model with the new understanding practice: better at yes/no ('the hat is green. is the hat red' type, 70% vs 34%) but worse at some everyday questions - not the one to chat with yet.


## 2026-12-07 14:35 - nM3: FIRST MODEL THAT ANSWERS ABOUT WHAT YOU JUST SAID (listening memory)
```powershell
python chat_fast.py pilot\nM3.pt --alwayson
```
Try: "the ball is red and the cup is blue. what color is the cup?" / "my hat is green. what color is my hat?" / "tom has a cat and mia has a dog. what does tom have?"
Works with the words it practised (things like ball cup hat lamp sock, basic colours, common names, pets).  Fails with other words (house/tree/purple -> nonsense, "my name is peter" -> wrong),
and yes/no questions almost always come out "no" (practice data was lopsided; being fixed).  Rewordings of ordinary questions .92 exact (nA2 .97), sums as before.

## 2026-12-07 17:42 - nW1: better at answering about what you just said
```powershell
python chat_fast.py pilot\nW1.pt --alwayson
```
Colour questions 92% right (nM3 83%), who-has 66% (52%). It now handles some words it was never taught ("my name is convert" -> "your name is convert"), but usually still garbles them ("peter" -> "piter").
Yes/no questions still mostly come out "no" (a fix is training). Rewordings of ordinary questions .90 exact (nM3 .92), sums as before.

## 2026-12-09 - nT4: current best
```powershell
python chat_fast.py pilot\nT4.pt --alwayson
```
Colour questions 97% right (nW1 92%), who-has 77% (66%), yes/no on familiar words 79% (it now says the fact first: "blue yes"; 'yes' answers are right only half the time).
Still weak: words it never practised, "say <word>", and spoken answers vary from run to run. Ordinary questions .90 as before.

## 2026-12-09 22:00 - nHr1: current best
```powershell
python chat_fast.py pilot\nHr1.pt --alwayson
```
First run after the learning-rate fix. On tests it never practised: colour questions 95%, who-has 81% (nT4 77%), say-a-word 39% (29%), pick 40% (23%), yes/no 73% (76%). Ordinary questions 92%.
Still weak: words it never learned (4-9% exact).

## 2026-12-10 08:30 - nHr3: current best
```powershell
python chat_fast.py pilot\nHr3.pt --alwayson
```
On tests it never practised: colour questions 97%, who-has 85% (nHr1 81%), pick 43%, say-a-word 34% (39%), yes/no 73%. Ordinary questions 93%.
Words it never learned: 11-14% exact (was 4-9%). For better yes/no (87%) use the other chain's nTr2.

## 2026-12-10 21:00 - nTr5: current best
```powershell
python chat_fast.py pilot\nTr5.pt --alwayson
```
On tests it never practised: colour questions 99%, yes/no 93%, who-has 84%. Ordinary questions 89%. Words it never learned: 11-15% exact.

## 2026-12-12 10:45 - nRm4: try its memory across sentences
```powershell
python chat_fast.py pilot\nRm4.pt --alwayson
```
The first model that can sometimes use something you said EARLIER (tell it "i have a fish", then ask "what do i have?"). On 150 such tests it gets 27% exactly right (without the new memory: 6%), so it is often wrong, and ordinary questions are a little worse (87% vs 91%). nTr5 above stays the best all-round model.

## 2026-12-12 21:55 - nRg1: best memory so far (tell it ONE thing, then ask)
```powershell
python chat_fast.py pilot\nRg1.pt --alwayson
```
On the laptop's memory test it gets 41% right (nRm4: 27%). Typed, one fact then the question, it got 5 of 6 (missed the name). It loses track once several things have been said, so restart the chat between facts. Ordinary questions are a bit weaker than older models (chat 83% vs nRm4 88%).

## 2026-12-13 05:30 - nRw1: much better memory (replaces nRg1)
```powershell
python chat_fast.py pilot\nRw1.pt --alwayson
```
The wider memory reader: on the big memory test 66% right (nRg1 52%, without either 47%); your name 52% (was 21%). Ordinary answers no worse on the laptop. Typed, one fact then the question: 4 of 6 clearly right, "anna" right but short, the name close ("juna"). Still weak in a long chat (2 of 6), so restart between facts.

## 2026-12-13 13:35 - nKe6: best memory now (sentence cue)
```powershell
python chat_fast.py pilot\nKe6.pt --alwayson
```
With two facts told it gets 63% (without the cue 50%, nRw1 43%); four facts 52% (nRw1 27%); one fact on the big test 68%.  Typed, one fact then the question: 5 of 6 right, the name close ("juna").  In one long chat: 3 right and 1 nearly of 6.  Ordinary questions are about the same (this PC, corrected: 80% vs 79% without the cue; the earlier '53%' was a fault in my test).

## 2026-12-13 15:20 - nRx1: best with one fact (newest laptop model)
```powershell
python chat_fast.py pilot\nRx1.pt --alwayson
```
One fact then the question: 82% on the big test, typed 6 of 6.  One long chat: 4 of 6 (hat and cat wrong).  When SEVERAL facts are told on the test, nKe6 is still better (two facts 63% vs 56%, four facts 52% vs 39%); the two are being combined (nTe1, on the laptop).

## 2026-12-13 19:28 - nKf6: best for LONGER chats (built-in sentence matching)
```powershell
python chat_fast.py pilot\nKf6.pt --alwayson
```
On the tests: four facts told then one asked 58% (nKe6 52%, nRx1 39%), two facts 64%, one fact 69% (nRx1 is still better with a single fact: 82%).  Typed: fresh chats 5 of 6, one long chat 4 right and 1 nearly of 6.  Ordinary questions 80%.

## 2026-12-13 20:55 - nTe1: BEST MODEL (use this one)
```powershell
python chat_fast.py pilot\nTe1.pt --alwayson
```
On the tests: one fact 84%, two facts told then one asked 80%, four facts 76% (before today the best four-fact score was 58%).  Typed: fresh chats 6 of 6, one long chat 6 of 6 facts.  A CHANGED fact is still unreliable (newer value 37%).  Ordinary questions 76% on this PC (the start model: 79%).

## 2026-12-14 06:25 - nTe3: BEST MODEL (use this one)
```powershell
python chat_fast.py pilot\nTe3.pt --alwayson
```
On the tests (compare nTe1): one fact 89% (84%), two facts told then one asked 87% (80%), four facts 79% (76%), ordinary questions 86% (79% on the same test).  A CHANGED fact is still unreliable (newer value 45%).  New words are still misspelled.  The chat program was also fixed today: a capital after a full stop made the voice pause in a way it had never heard.

## 2026-12-14 06:50 - nUp1: BEST MODEL (use this one; replaces nTe3)
```powershell
python chat_fast.py pilot\nUp1.pt --alwayson
```
New: it usually takes the NEWER fact when you change one ("my hat is blue" then "my hat is red"): 79% on the test (nTe3 44%), typed 2 of 2.  The rest is level with nTe3: one fact 88%, two facts 85%, four facts 80%, ordinary questions 87%.  New words are still misspelled.

## 2026-12-15 06:50 - nUm1: BEST MODEL (use this one; replaces nUp1)
```powershell
python chat_fast.py pilot\nUm1.pt --alwayson
```
nUm1 = nUp1 + two more rounds of memory practice (single facts, changed facts with another thing mentioned between). Same conversation tests, paired against nUp1 (the old best):
one fact .884 -> .911 (+.027), two facts told .853 -> .884 (+.031), four facts .796 -> .862 (+.067), changed fact newer .798 -> .836, ordinary questions .863 -> .900.
Chat exam through the user's own path: 134/160 (nUp1 131/160): ordinary parts level; "two facts, then ask" 12/20 (it still often answers about the wrong fact); "say a common word" 11/20 (spelling of new words is still weak).
nUc1 (same training without the mix) is level with it on memory; the extra gain on the FIRST of two facts is not confirmed (22/24 vs 18/24 on one set of pairs, 17/24 vs 16/24 on another).

## 2026-12-15 13:55 - nUq1: BEST MODEL (use this one; replaces nUm1)
`python chat_fast.py pilot\nUq1.pt --alwayson`
Double memory-practice dose. Paired against nUm1: one fact +.023, two facts +.032, four facts +.042, changed fact +.004; chat exam 134/160 (same as nUm1) with "two facts, then ask" 17/20 (nUm1 12/20); "say a common word" is lower at 8/20 (nUm1 11/20), which is within exam noise but worth watching.

## 2026-12-15 21:05 - nUs1: BEST MODEL (use this one; replaces nUq1)
`python chat_fast.py pilot\nUs1.pt --alwayson`
Strong memory-practice dose in one round. Paired against the plain-round control (nUn1): one fact +.027, two facts +.033, four facts +.027, changed fact .840 -> .860; ordinary questions .886 -> .852 (a real cost, about -.03). Chat exam 137/160 (nUq1 134, nUm1 134): two facts then ask 16/20, a changed fact 17/20, my name 18/20, who has what 15/20, say a common word 11/20. One seed so far; a seed-2 repeat (nUu1) and plain-round recovery runs are queued.

## 2026-12-16 12:45 - nUv1: BEST MODEL (use this one; replaces nUs1)
`python chat_fast.py pilot\nUv1.pt --alwayson`
Strong memory-practice dose, then a plain round. On a new, larger, leak-free test of 320 fresh phrasings it scores .687 against .647 for nUm1 (+.040 +-.016) and .648 for nUs1; on memory it is +.013 / +.023 / +.018 over plain rounds only (nUn1) and close to nUs1. The same recipe on a second seed (nUw1) repeats: ordinary +.023, memory +.03 / +.04 / +.02 over the control. (The chat exam, 160 items, gives nUv1 130 vs nUs1 137: it is too coarse to separate them.) nUs1 / nUu1 keep slightly more memory if that is all you want.

2026-12-17: the chat window now corrects spelling of words that are not words (it shows what the model really wrote next to it). Turn off with `--nospell`. Typed '2*2' is read to the model as '2 times 2'.

## 2026-12-17 07:15 - nUc3: BEST MODEL (use this one; replaces nUv1)
`python chat_fast.py pilot\nUc3.pt --alwayson`
Third dose-then-plain cycle (six rounds from nUm1). Against nUv1: one fact .954 (.933), two facts .939 (.921), four facts .933 (.904), changed fact .889 (.871), ordinary questions .896 (.910, inside the noise); chat exam 135/160 (130); your-test exam 17/88 (16). The general-skills training now running starts from nUv1 and will be compared with both.
