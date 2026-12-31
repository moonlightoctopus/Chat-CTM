"""Does it talk?  python talk_eval.py model.pt [n_items]
For each unseen question (data_p16u.pt): it hears the question, then SPEAKS the reply as sound (free-running: it hears its own last frame).
 * l1       : mean |generated - Piper's rendering| (normalised log-mel), vs a 'silence' baseline and vs speaking the AVERAGE reply
 * ear      : its OWN hearing head reads the sound it just made (round trip) -> character accuracy vs the right reply
 * ear_ceil : the same ear reading Piper's real rendering of the reply (the ceiling)
 * ear_floor: the ear reading silence (the floor)"""
import sys, json, re, torch, torch.nn.functional as F
sys.path.insert(0, "."); import stream as st_
ck = torch.load(sys.argv[1], map_location="cpu"); cfg = ck["cfg"]; st = ck["stats"]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 40
import os; FORCED = bool(int(os.environ.get("TALK_FORCED", "0")))     # 1: each frame sees the TRUE previous frame (teacher forcing) - separates blur from drift
assert cfg.get("talk"), "this model has no talking head"
stride = cfg.get("stride", 1); st_.STRIDE = stride; st_.S = 4 if stride == 1 else max(2, 4 // stride); st_.LATENCY = 24 // stride
S, LAT, NONE, QUIET = st_.S, st_.LATENCY, st_.NONE, st_.QUIET
m = st_.build(cfg); print(m.load_state_dict(ck["model"], strict=False)); m.eval()
sil = ((st["floor"] - st["mean"]) / st["std"])[None]; m.silence.copy_(sil[0])
pool = (lambda x: F.avg_pool1d(x.T[None], stride, stride, ceil_mode=True)[0].T) if stride > 1 else (lambda x: x)
norm = lambda x: pool((x.float() - st["mean"]) / st["std"])
clean = lambda s: re.sub(r"\s+", " ", re.sub(r"[^a-z' ]", " ", s.lower())).strip()
sp = torch.load("speech_out/reply_mels.pt"); d = torch.load("data_p16u.pt")
items = [(norm(mel), me["reply"]) for mel, me in zip(d["mels"], d["meta"]) if me["tag"] == "v0" and me["reply"] in sp][:N]
def ed(a, b):
    p = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        q = [i]
        for j, y in enumerate(b, 1): q.append(min(p[j] + 1, q[-1] + 1, p[j - 1] + (x != y)))
        p = q
    return p[-1]
def forced_gen(g, f, prev):                                                   # the head fed the TRUE previous frame at every step
    with torch.no_grad():
        x = torch.cat([torch.tanh(m.t_in(torch.cat([g.float(), f.float()], -1))), torch.tanh(m.t_prev(prev.float()))], -1)
        return m.t_out(m.t_gru(x)[0])[0]
def ear(frames):                                                              # what does its own hearing head make of this sound?
    M = torch.cat([sil.expand(8, -1), frames, sil.expand(24, -1)])[None]; FB = torch.full((1, len(M[0])), NONE)
    with torch.no_grad(): hl = m(M, FB)[1][0]
    p = hl.argmax(-1).tolist(); out, last = [], -1
    for c in p:
        if c != last and c != 256: out.append(c)
        last = c
    return clean(bytes(c for c in out if c < 256).decode("latin1"))
acc = dict(gen=[], ceil=[], floor=[], mean=[]); l1 = dict(gen=[], sil=[]); ex = dict(gen=0, ceil=0, floor=0)
gold_mean = torch.stack([norm(v).mean(0) for v in sp.values()][:500]).mean(0)
for mel, reply in items:
    tgt = norm(sp[reply]); T = len(tgt); letters = list(reply.encode("latin1"))
    n = LAT + max(len(letters) * S + 8, T + 6); M = torch.cat([sil.expand(10, -1), mel, sil.expand(n, -1)]); pend = 10 + len(mel)
    FB = torch.full((len(M),), NONE)
    for i, c in enumerate(letters): s0 = pend + LAT + i * S; FB[s0 + 1: s0 + 1 + S] = c
    with torch.no_grad(): m(M[None], FB[None]); g = m._gm[:, pend + LAT: pend + LAT + T]; f = m._tf[:, pend + LAT: pend + LAT + T]; m._amask = torch.zeros(1, T, dtype=torch.bool); m._amask[0, :min(T, len(letters) * S + S + 2)] = True; gen = (m.talk_generate(g, f)[0] if not FORCED else forced_gen(g, f, torch.cat([torch.zeros(1, 1, 40), tgt[None, :-1]], 1)))
    l1["gen"].append(float((gen - tgt).abs().mean())); l1["sil"].append(float((sil - tgt).abs().mean()))
    ref = clean(reply)
    for k, fr in (("gen", gen), ("ceil", tgt), ("floor", sil.expand(T, -1))):
        hyp = ear(fr); acc[k].append(1 - min(1.0, ed(hyp, ref) / max(1, len(ref)))); ex[k] += int(hyp == ref)
print(f"items {len(items)}  L1 generated {sum(l1['gen'])/len(items):.3f} | silence baseline {sum(l1['sil'])/len(items):.3f}")
print(f"ear character accuracy: its own speech {sum(acc['gen'])/len(items):.3f} (exact {ex['gen']}/{len(items)}) | Piper ceiling {sum(acc['ceil'])/len(items):.3f} (exact {ex['ceil']}/{len(items)}) | silence floor {sum(acc['floor'])/len(items):.3f}")
