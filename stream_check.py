"""Ask the always-on model typed questions (spoken to it with the Piper voice) one after another in ONE running stream, and show what it answered.
python stream_check.py pilot/st_best.pt [more prompts ...]"""
import sys, torch, online
from stream import build, run_live

DEFAULT = ["Hi!", "How are you?", "What is your name?", "What is two plus three?", "What comes after nine?", "Which is bigger, four or seven?",
           "Is six odd or even?", "Spell cat.", "Say hello.", "What color is the sky?", "What is the capital of France?", "What does a cow say?",
           "What is the opposite of hot?", "What day comes after Monday?", "I am tired.", "My name is Anna.", "Thank you!", "Good night."]
ck = torch.load(sys.argv[1], map_location="cpu"); cfg = ck["cfg"]; st = ck["stats"]
m = build(cfg); m.load_state_dict(ck["model"]); m.eval()
sil = ((st["floor"] - st["mean"]) / st["std"]); m.silence.copy_(sil)
prompts = sys.argv[2:] or DEFAULT
parts, marks, t = [], [], 0
for p in prompts:
    gap = sil.expand(60, -1) + 0.3 * torch.randn(60, 40); parts.append(gap); t += 60
    mel = online.hear(p, st, "piper", "x", 0)[0]; parts.append(mel); t += len(mel); start = t
    after = sil.expand(160, -1) + 0.3 * torch.randn(160, 40); parts.append(after); t += 160
    marks.append((p, start, t))
said = run_live(m, torch.cat(parts), sil[None])
for p, a, b in marks:
    print(f"you> {p:34s} ctm> {''.join(c for tt, c in said if a <= tt < b)}")
