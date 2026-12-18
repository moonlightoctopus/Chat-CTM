"""python build_math2.py : two MORE renderings (v2, v3: new random Piper voice / speed settings) of the math school's training questions (the same prompts as data_math.pt) -> data_math2.pt
More acoustic variety for the same number words in sentences: the model has to recognise a number word, not a memorised recording."""
import random
import data_pipeline as dp, chat_synth18 as m
g = random.Random(2468)
variants = [dict(voice=f"piper:{g.uniform(0.45, 0.95):.2f}", rate=round(g.uniform(-2.5, 2.5), 2), tag=f"v{i + 2}") for i in range(2)]
dp.build(m.train_pairs(), "data_math2.pt", "wav_math2", "piper", variants)
print("MATH2 DONE", flush=True)
