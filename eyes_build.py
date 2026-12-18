"""Render the question audio of the eyes world (Piper, 3 renderings each) -> data_eyes.pt  (pictures are drawn fresh at training time).
   python eyes_build.py"""
import torch, eyes_world, data_pipeline as dp
B = eyes_world.bank(); pairs = [(b["text"].lower(), b["text"].lower()) for b in B]
V = [dict(voice=f"piper:{n}", rate=r, tag=f"v{i}") for i, (n, r) in enumerate([(0.55, 0.0), (0.75, 1.0), (0.9, -1.0)])]
dp.build(pairs, "data_eyes.pt", "wav_eyes", "piper", V)
d = torch.load("data_eyes.pt"); d["bank"] = B; torch.save(d, "data_eyes.pt"); print(len(B), "question texts;", sum(b["split"] == "unseen" for b in B), "unseen wordings")
