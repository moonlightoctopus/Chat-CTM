"""python build_p20.py : render the extra wordings (chat_synth21) with Piper, one rendering each -> data_p20.pt"""
import random
import data_pipeline as dp, chat_synth21 as m
g = random.Random(9876)
dp.build(m.synth_pairs(), "data_p20.pt", "wav_p20", "piper", [dict(voice=f"piper:{g.uniform(0.45, 0.95):.2f}", rate=round(g.uniform(-2.5, 2.5), 2), tag="v0")])
print("P20 DONE", flush=True)
