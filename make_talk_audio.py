"""Turn what the talking head says into sound you can listen to.  python make_talk_audio.py model.pt out.wav [n_items]
Per reply: (1) what the MODEL says (free-running, hearing itself), (2) Piper's target through the SAME crude vocoder, (3) Piper's real recording.
The vocoder is Griffin-Lim on a 40-band mel, so everything is muffled/robotic; compare (1) against (2), not against (3)."""
import sys, json, re, wave, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "."); import stream as st_, data_pipeline as dp
ck = torch.load(sys.argv[1], map_location="cpu"); cfg = ck["cfg"]; st = ck["stats"]; OUT = sys.argv[2]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 8
stride = cfg.get("stride", 1); st_.STRIDE = stride; st_.S = 4 if stride == 1 else max(2, 4 // stride); st_.LATENCY = 24 // stride
S, LAT, NONE = st_.S, st_.LATENCY, st_.NONE
m = st_.build(cfg); m.load_state_dict(ck["model"], strict=False); m.eval()
sil = ((st["floor"] - st["mean"]) / st["std"])[None]; m.silence.copy_(sil[0])
pool = (lambda x: F.avg_pool1d(x.T[None], stride, stride, ceil_mode=True)[0].T) if stride > 1 else (lambda x: x)
norm = lambda x: pool((x.float() - st["mean"]) / st["std"])
sp = torch.load("speech_out/reply_mels.pt"); ids = json.load(open("speech_out/reply_ids.json")); d = torch.load("data_p16u.pt")
items = []; seen = set()
for mel, me in zip(d["mels"], d["meta"]):
    if me["tag"] == "v0" and me["reply"] in sp and me["reply"] in ids and me["reply"] not in seen and 3 <= len(me["reply"]) <= int(__import__("os").environ.get("MAXLEN", "30")): items.append((norm(mel), me["reply"])); seen.add(me["reply"])
if int(__import__("os").environ.get("SPREAD", "0")):                                       # SPREAD=1: N replies spread evenly from the shortest to the longest
    items.sort(key=lambda t: len(t[1])); items = [items[int(i * (len(items) - 1) / max(1, N - 1))] for i in range(N)]
else: items = items[:N]
FB = dp._FB.astype(np.float64); W = FB / np.maximum(FB.sum(0, keepdims=True), 1e-9)        # mel power -> linear power: weighted by each band's share
win = np.hanning(dp.N_FFT)
def vocode(logmel, iters=80):                                                              # (frames, 40) natural-log mel power at 10 ms -> 16 kHz audio
    p = np.maximum(np.exp(logmel.astype(np.float64)) - 1e-6, 0) @ W; mag = np.sqrt(np.maximum(p, 1e-12)); n = len(mag)
    rng = np.random.RandomState(0); ph = np.exp(2j * np.pi * rng.rand(*mag.shape)); L = dp.HOP * (n - 1) + dp.N_FFT
    idx = np.arange(dp.N_FFT)[None, :] + dp.HOP * np.arange(n)[:, None]; norm_w = np.zeros(L); np.add.at(norm_w, idx, win[None, :] ** 2 * np.ones((n, 1))); norm_w = np.maximum(norm_w, 1e-8)
    for _ in range(iters):
        x = np.zeros(L); np.add.at(x, idx, np.fft.irfft(mag * ph, dp.N_FFT, axis=1) * win[None, :]); x /= norm_w
        ph = np.exp(1j * np.angle(np.fft.rfft(x[idx] * win[None, :], axis=1)))
    x = np.zeros(L); np.add.at(x, idx, np.fft.irfft(mag * ph, dp.N_FFT, axis=1) * win[None, :]); x /= norm_w
    return x / max(np.abs(x).max(), 1e-6) * 0.6
def denorm(fr):                                                                            # model frames (20 ms, normalised) -> natural-log mel at 10 ms
    x = fr * st["std"] + st["mean"]; return x.repeat_interleave(stride, 0).numpy() if stride > 1 else x.numpy()
def real_wav(reply):
    with wave.open(f"speech_out/wavs/{ids[reply]}.wav") as w: return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float64) / 32768 * 0.6
gap = lambda s: np.zeros(int(16000 * s))
audio = [gap(0.3)]; PARTS = []
for mel, reply in items:
    tgt = norm(sp[reply]); T = len(tgt); letters = list(reply.encode("latin1")); n = LAT + max(len(letters) * S + 8, T + 6)
    M = torch.cat([sil.expand(10, -1), mel, sil.expand(n, -1)]); pend = 10 + len(mel); FBv = torch.full((len(M),), NONE)
    for i, c in enumerate(letters): s0 = pend + LAT + i * S; FBv[s0 + 1: s0 + 1 + S] = c
    with torch.no_grad():
        m(M[None], FBv[None]); g = m._gm[:, pend + LAT: pend + LAT + T]; f = m._tf[:, pend + LAT: pend + LAT + T]
        m._amask = torch.zeros(1, T, dtype=torch.bool); m._amask[0, :min(T, len(letters) * S + S + 2)] = True; gen = m.talk_generate(g, f)[0]
    print(reply, flush=True)
    a1, a2, a3 = vocode(denorm(gen)), vocode(denorm(tgt)), real_wav(reply); PARTS.append((reply, a1, a2, a3))
    audio += [a1, gap(0.8), a2, gap(0.8), a3, gap(2.2)]
x = np.concatenate(audio)
with wave.open(OUT, "wb") as w: w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes((np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes())
print("wrote", OUT, f"{len(x)/16000:.0f} s")

import pickle; pickle.dump(PARTS, open(OUT.replace('.wav', '.parts.pkl'), 'wb'))
