"""python build_math.py : render the MATH SCHOOL with Piper -> data_math.pt (train, 2 renderings v0 v1), data_mathu.pt (unseen wordings, v0), data_mathh.pt (never-practised combinations, v0)"""
import random, sys
import data_pipeline as dp, chat_synth18 as m
g = random.Random(1234)
def variants(n): return [dict(voice=f"piper:{g.uniform(0.45, 0.95):.2f}", rate=round(g.uniform(-2.5, 2.5), 2), tag=f"v{i}") for i in range(n)]
dp.build(m.unseen_pairs(), "data_mathu.pt", "wav_mathu", "piper", variants(1))
dp.build(m.held_pairs(), "data_mathh.pt", "wav_mathh", "piper", variants(1))
dp.build(m.train_pairs(), "data_math.pt", "wav_math", "piper", variants(2))
print("MATH DATA DONE", flush=True)
