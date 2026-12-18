"""NATURAL echo exercises: Piper speaks the whole phrase "say <word>" (not spliced), 3 renderings of each wordbank word -> data_say.pt.   python build_say.py"""
import torch, data_pipeline as dp
words = sorted({m["prompt"] for m in torch.load("data_wordbank.pt")["meta"]} - {"say"}); print(len(words), "words")
V = [dict(voice=f"piper:{n}", rate=r, tag=f"w{i}") for i, (n, r) in enumerate([(0.5, 0.0), (0.7, 1.0), (0.9, -1.0)])]
dp.build([(f"say {w}", w) for w in words], "data_say.pt", "wav_say", "piper", V)
