"""python build_p19.py : render the extra wordings (chat_synth20) with Piper, one rendering each -> data_p19.pt"""
import random
import data_pipeline as dp, chat_synth20 as m
g = random.Random(8765)
dp.build(m.synth_pairs(), "data_p19.pt", "wav_p19", "piper", [dict(voice=f"piper:{g.uniform(0.45, 0.95):.2f}", rate=round(g.uniform(-2.5, 2.5), 2), tag="v0")])
print("P19 DONE", flush=True)
