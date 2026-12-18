"""python build_mathh2.py : a LARGER never-practised-combinations test (data_mathh2.pt): the same held-out combinations as data_mathh.pt, 6 new wordings each, new random Piper voices -> ~800 utterances (less noise than the 130 of data_mathh.pt)"""
import random
import data_pipeline as dp, chat_synth18 as m
g = random.Random(1357)
dp.build(m.held_pairs(per_fact=6, seed=77), "data_mathh2.pt", "wav_mathh2", "piper", [dict(voice=f"piper:{g.uniform(0.45, 0.95):.2f}", rate=round(g.uniform(-2.5, 2.5), 2), tag="v0")])
print("MATHH2 DONE", flush=True)
