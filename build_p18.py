"""python build_p18.py : render the extra wordings (chat_synth19) with Piper, one rendering each -> data_p18.pt"""
import random
import data_pipeline as dp, chat_synth19 as m
g = random.Random(4321)
dp.build(m.synth_pairs(), "data_p18.pt", "wav_p18", "piper", [dict(voice=f"piper:{g.uniform(0.45, 0.95):.2f}", rate=round(g.uniform(-2.5, 2.5), 2), tag="v0")])
print("P18 DONE", flush=True)
