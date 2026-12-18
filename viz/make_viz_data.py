"""Record the always-on CA brain while it hears questions (fresh Piper speech) and answers: per moment, every cell's activation
(mean |tanh| over its signals, 0-255), what it heard and what it said.  -> viz/frames.json"""
import json, base64, sys, torch, numpy as np
sys.path.insert(0, ".")
import online, stream
from ca import NONE
ck = torch.load("pilot/st_best.pt", map_location="cpu"); m = stream.build(ck["cfg"]); m.load_state_dict(ck["model"]); m.eval(); st = ck["stats"]
sil = ((st["floor"] - st["mean"]) / st["std"]); m.silence.copy_(sil)
prompts = ["Hi!", "What color is the sky?", "What does a cow say?", "What is two plus three?"]
parts, marks, t = [], [], 0
torch.manual_seed(1)
for p in prompts:
    g = sil.expand(50, -1) + 0.3 * torch.randn(50, 40); parts.append(g); t += 50
    mel = online.hear(p, st, "piper", "x", 0)[0]; parts.append(mel); marks.append(dict(text=p, start=t, end=t + len(mel))); t += len(mel)
    a = sil.expand(130, -1) + 0.3 * torch.randn(130, 40); parts.append(a); t += 130
M = torch.cat(parts)
frames, said, energy = [], [], []
with torch.no_grad():
    x, h = m.zero_state(1, M[None]); fb_c, left, prev = NONE, 0, stream.QUIET
    for i in range(len(M)):
        fb = torch.full((1,), fb_c if left > 0 else NONE); left -= 1
        x, h = m.step(x, h, M[i][None], fb)
        c = int(m.speak_logits(x).argmax(1))
        if c != stream.QUIET and c != prev: said.append(dict(t=i, ch=chr(c))); fb_c, left = c, stream.S
        prev = c
        frames.append(torch.tanh(x[0]).numpy().copy())      # (C,G,G,G) every signal of every cell
        energy.append(round(float(M[i].mean()), 3))
A = np.stack(frames)                                       # (T,C,G,G,G)
# activation of a cell = how strongly its signals are firing compared with its own resting level (mean over time):
# the grid's cells sit far from zero all the time, so raw values saturate; the change is what carries the information
rest = A.mean(0, keepdims=True)
act = np.abs(A - rest).mean(1)                              # (T,G,G,G)
hi = np.percentile(act, 99.5)
q = np.clip(act / hi * 255, 0, 255).astype(np.uint8)
frames_b64 = [base64.b64encode(f.tobytes()).decode() for f in q]
json.dump(dict(G=m.G, C=m.C, moment_ms=10, frames=frames_b64, said=said, heard=marks, energy=energy), open("viz/frames.json", "w"))
print("activation scale (99.5th percentile of |signal - its resting level|):", round(float(hi), 3), " median byte", int(np.median(q)))
print(len(frames), "frames;", "said:", "".join(s["ch"] for s in said))
