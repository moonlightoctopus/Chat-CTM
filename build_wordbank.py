"""Word bank for SPLICED questions: every word of the question world rendered alone by Piper, 3 renderings each  -> data_wordbank.pt
   (the trainer trims the silence, speeds the word up a little and splices words into sentences; see stream.py --splice).   python build_wordbank.py"""
import re, torch, data_pipeline as dp, chat_synth17 as c17, eyes_world
words = set(w for q, a in c17.synth_pairs() for w in re.findall(r"[a-z']+", q.lower()))
import chat_synth16 as c16; words |= set(w for q, a in c16.unseen_pairs(80) for w in re.findall(r"[a-z']+", q.lower()))
words |= set(w for b in eyes_world.bank() for w in re.findall(r"[a-z']+", b["text"].lower()))
words = sorted(words); print(len(words), "words")
V = [dict(voice=f"piper:{n}", rate=r, tag=f"w{i}") for i, (n, r) in enumerate([(0.5, 0.0), (0.7, 1.0), (0.9, -1.0)])]
dp.build([(w, w) for w in words], "data_wordbank.pt", "wav_wordbank", "piper", V)
