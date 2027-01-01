"""An independent judge: does a speech recogniser (Whisper) understand the model's speech?  (run in the asr venv)
python asr_check.py parts.pkl   -- per reply: what Whisper hears for (1) the model, (2) Piper's target through the same vocoder, (3) Piper's real recording"""
import sys, pickle, re, numpy as np
from faster_whisper import WhisperModel
parts = pickle.load(open(sys.argv[1], "rb")); wm = WhisperModel("base.en", device="cpu", compute_type="int8", cpu_threads=2)
clean = lambda s: re.sub(r"\s+", " ", re.sub(r"[^a-z' ]", " ", s.lower())).strip()
def ed(a, b):
    p = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        q = [i]
        for j, y in enumerate(b, 1): q.append(min(p[j] + 1, q[-1] + 1, p[j - 1] + (x != y)))
        p = q
    return p[-1]
def hear(x):
    x = np.concatenate([np.zeros(8000), x, np.zeros(8000)]).astype(np.float32)
    seg, _ = wm.transcribe(x, language="en", beam_size=1, temperature=0.0, condition_on_previous_text=False, vad_filter=False)
    return clean(" ".join(s.text for s in seg))
acc = [[], [], []]; ex = [0, 0, 0]
for reply, a1, a2, a3 in parts:
    ref = clean(reply); hy = [hear(a) for a in (a1, a2, a3)]
    for k, h in enumerate(hy): acc[k].append(1 - min(1.0, ed(h, ref) / max(1, len(ref)))); ex[k] += int(h == ref)
    print(f"{ref!r:32} model:{hy[0]!r:28} piperVoc:{hy[1]!r:28} real:{hy[2]!r}", flush=True)
n = len(parts)
print(f"\nWhisper character accuracy over {n} replies: model {np.mean(acc[0]):.3f} (exact {ex[0]}) | Piper via same vocoder {np.mean(acc[1]):.3f} (exact {ex[1]}) | real Piper {np.mean(acc[2]):.3f} (exact {ex[2]})")
