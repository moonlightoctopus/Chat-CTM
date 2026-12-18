"""Speech OUT: the network hears the question and answers with SOUND - one continuous stream of cochlea frames - while hearing its own voice.
No letters anywhere at chat time.  Replies to imitate are the same Piper voice saying the reply (a training aid, like text was).

  python speak.py train --data data_p13.pt --init pilot/hc2_f.pt --minutes 90 --out pilot/sp1.pt
  python speak.py test  pilot/sp1.pt           # speaks the 10 chat-check prompts -> pilot/speak_out/*.wav, and what a listener (hearing model) hears
  python speak.py say   pilot/sp1.pt "Hi!"     # one prompt -> pilot/speak_out/say.wav

Each reply frame: input = the frame it just produced (it hears itself), output = the next frame (+ a 'done talking' signal)."""
import argparse, os, random, time, wave, difflib, re
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import data_pipeline as dp
from ctm import CTM, NONE

HERE = os.path.dirname(os.path.abspath(__file__))
TAIL = 12                                                     # silent frames between the question and the answer (time to think)


class Voice(nn.Module):
    """speaking 'motor' heads on the output neurons"""
    def __init__(self, n_out, n_mel=40):
        super().__init__(); self.frame = nn.Linear(n_out, n_mel); self.stop = nn.Linear(n_out, 1)


def build_model(n, init):
    ck = torch.load(init, map_location="cpu") if init else None
    cfg = ck.get("cfg", {}) if isinstance(ck, dict) and "cfg" in ck else {}
    m = CTM(n=cfg.get("n", n), k_local=cfg.get("k_local", 16), g=cfg.get("g", 1.1), plastic=False, n_in=cfg.get("n_in", 48), n_fb=cfg.get("n_fb", 16), n_out=cfg.get("n_out", 64))
    if ck is not None: print("init", m.load_state_dict(ck["model"] if "model" in ck else ck, strict=False).missing_keys[:3])
    return m, Voice(m.n_out), cfg


def reply_mels(replies, stats, wav_dir):
    """speak every distinct reply once with the Piper voice -> normalised mel frames"""
    import hashlib
    rs = sorted(set(replies)); items = [dict(id="r_" + hashlib.md5(r.encode()).hexdigest()[:12], text=r, voice="piper", rate=0) for r in rs]   # file name from the text: never reuse a wrong wav
    dp.synth(items, wav_dir, "piper")
    out = {}
    for it, r in zip(items, rs):
        m = torch.from_numpy(dp.logmel(os.path.join(wav_dir, it["id"] + ".wav")))
        e = m.mean(1); keep = (e > e.min() + 0.10 * (e.max() - e.min())).nonzero()         # trim only real silence (keep soft onsets like 'h')
        m = m[max(0, keep.min() - 4): keep.max() + 5] if len(keep) else m
        out[r] = (m - stats["mean"]) / stats["std"]
    return out


def run(m, voice, q, sil, y=None, gen_len=0, feed_noise=0.0, self_feed=0.0):
    """q (B,Tq,40) question frames (silence-padded); y (B,Tr,40) target reply frames (teacher forcing) or None with gen_len for free speaking.
    returns predicted frames (B,T,40) and stop logits (B,T)."""
    B = q.shape[0]; w, K = m.edge_weights(); v = q.new_zeros(B, m.n); H = q.new_zeros(B, 1)
    none = torch.full((B,), NONE, dtype=torch.long)
    for t in range(q.shape[1]): v, H = m.step(v, H, q[:, t], none, w, K)
    for _ in range(TAIL): v, H = m.step(v, H, sil.expand(B, -1), none, w, K)
    prev = sil.expand(B, -1); frames, stops = [], []
    T = y.shape[1] if y is not None else gen_len
    for t in range(T):
        v, H = m.step(v, H, prev, none, w, K)
        o = torch.tanh(v[:, m.out_sl]); f = voice.frame(o); frames.append(f); stops.append(voice.stop(o).squeeze(-1))
        if y is not None:
            prev = y[:, t] + (feed_noise * torch.randn_like(y[:, t]) if feed_noise else 0)     # hears the right frame (slightly blurred, so its own blur is familiar)
            if self_feed > 0:                                                                   # ...or, as when really talking, its own last frame
                own = (torch.rand(B, 1) < self_feed).float(); prev = own * f.detach() + (1 - own) * prev
        else:
            prev = f
    return torch.stack(frames, 1), torch.stack(stops, 1)


def train(a):
    torch.set_num_threads(a.threads); random.seed(0); torch.manual_seed(0)
    d = torch.load(a.data); st = d["stats"]; sil = ((st["floor"] - st["mean"]) / st["std"])[None]
    m, voice, cfg = build_model(512, a.init); m.silence.copy_(sil[0])
    _ck = torch.load(a.init, map_location='cpu') if a.init else {}
    if isinstance(_ck, dict) and 'voice' in _ck: voice.load_state_dict(_ck['voice']); print('voice heads loaded too')
    R = reply_mels([me["reply"] for me in d["meta"]], st, os.path.join(HERE, "pilot", "wav_replies"))
    items = [(((mel.float() - st["mean"]) / st["std"]), R[me["reply"]], me["reply"], me["tag"]) for mel, me in zip(d["mels"], d["meta"])]
    train_i = [x for x in items if x[3] != "dfast"]; test_i = [x for x in items if x[3] == "dfast"]
    print(f"{len(train_i)} train utterances, {len(test_i)} held-out (fast speed); {len(R)} spoken replies, mean {np.mean([len(v) for v in R.values()]):.0f} frames", flush=True)
    params = list(m.parameters()) + list(voice.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4)
    t0 = time.time(); it = 0; best = 1e9
    while time.time() - t0 < a.minutes * 60:
        it += 1
        for g in opt.param_groups: g["lr"] = a.lr * min(1, it / 50) * (0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * min(1, (time.time() - t0) / (a.minutes * 60)))))
        b = random.sample(train_i, a.bs)
        Tq = max(len(x[0]) for x in b); Tr = max(len(x[1]) for x in b) + 4
        q = torch.stack([torch.cat([x[0], sil.expand(Tq - len(x[0]), -1)]) for x in b])
        y = torch.stack([torch.cat([x[1], sil.expand(Tr - len(x[1]), -1)]) for x in b])
        lens = torch.tensor([len(x[1]) for x in b]); tt = torch.arange(Tr)[None]
        mask = (tt < lens[:, None] + 3).float(); stop_t = (tt >= lens[:, None]).float()
        aug = 1 + 0.1 * torch.randn(q.shape[0], 1, 1)
        f, s = run(m, voice, q * aug, sil, y=y, feed_noise=a.feed_noise, self_feed=a.self_feed)
        l_frame = ((f - y).abs().mean(-1) * mask).sum() / mask.sum()
        l_stop = (F.binary_cross_entropy_with_logits(s, stop_t, reduction="none") * mask).sum() / mask.sum()
        loss = l_frame + 0.3 * l_stop
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        if it % 25 == 0: print(f"it {it:5d} frame-L1 {l_frame.item():.3f} stop {l_stop.item():.3f} [{(time.time()-t0)/60:.1f} min]", flush=True)
        if it % a.eval_every == 0:
            torch.save(dict(model=m.state_dict(), voice=voice.state_dict(), stats=st, cfg=cfg), a.out)
            sc = self_heard(m, voice, test_i[:40], sil, st)
            print(f"   free speaking, held-out speed: reply heard back exact {sc[0]:.2f} sim {sc[1]:.2f}   e.g. {sc[2]}", flush=True)
            if -sc[1] < best: best = -sc[1]; torch.save(dict(model=m.state_dict(), voice=voice.state_dict(), stats=st, cfg=cfg), a.out + ".best")
    torch.save(dict(model=m.state_dict(), voice=voice.state_dict(), stats=st, cfg=cfg), a.out); print("done", flush=True)


_LISTENER = {}
def listener(stats):
    """a separate hearing model (the inner-speech model, which hears this voice) that transcribes what was said"""
    if "m" not in _LISTENER:
        import online
        lm, lst = online.load(os.path.join(HERE, "pilot", "hc2_f.pt"), os.path.join(HERE, "data_toy.pt")); _LISTENER["m"] = lm; _LISTENER["st"] = lst
    return _LISTENER["m"]


def hear_back(frames, st):
    """what the listener model hears in these (speaker-normalised) frames: convert to its own normalisation, add silence around, transcribe"""
    lm = listener(st); lst = _LISTENER["st"]
    x = (frames * st["std"] + st["mean"] - lst["mean"]) / lst["std"]; s = lm.silence[None]
    return bytes(lm.transcribe(torch.cat([s.expand(20, -1), x, s.expand(30, -1)])[None])).decode("latin1").strip()


@torch.no_grad()
def speak(m, voice, qmel, sil, max_frames=120):
    f, s = run(m, voice, qmel[None], sil, gen_len=max_frames)
    stop = (torch.sigmoid(s[0]) > 0.5).nonzero()
    n = int(stop[0]) if len(stop) else max_frames
    return f[0, :max(n, 1)]


@torch.no_grad()
def self_heard(m, voice, items, sil, st):
    lm = listener(st); m.eval(); ex = 0; sims = []; eg = ""
    for qmel, _, reply, _ in items:
        out = speak(m, voice, qmel, sil)
        heard = hear_back(out, st)
        want = re.sub(r"[^a-z' ]", "", reply); ex += heard == want; sims.append(difflib.SequenceMatcher(None, heard, want).ratio())
        if len(eg) < 120: eg += f"{want!r}->{heard!r} "
    m.train()
    return ex / len(items), float(np.mean(sims)), eg


def to_wav(mel_norm, st, path, iters=40):
    """approximate inversion (no neural vocoder): log-mel -> power spectrum via the filterbank pseudo-inverse -> Griffin-Lim phase"""
    lm = (mel_norm * st["std"] + st["mean"]).numpy()
    P = np.clip(np.exp(lm) @ np.linalg.pinv(dp._FB).T, 0, None); Mag = np.sqrt(P)              # (T, n_fft/2+1)
    T = Mag.shape[0]; N, Hp = dp.N_FFT, dp.HOP; win = np.hanning(N); L = N + Hp * (T - 1)
    ang = np.exp(2j * np.pi * np.random.rand(*Mag.shape))
    for _ in range(iters):
        X = Mag * ang; x = np.zeros(L); wsum = np.zeros(L)
        fr = np.fft.irfft(X, n=N, axis=1) * win
        for t in range(T): x[t * Hp: t * Hp + N] += fr[t]; wsum[t * Hp: t * Hp + N] += win ** 2
        x /= np.maximum(wsum, 1e-6)
        idx = np.arange(N)[None, :] + Hp * np.arange(T)[:, None]
        ang = np.exp(1j * np.angle(np.fft.rfft(x[idx] * win, axis=1)))
    x = x / (np.abs(x).max() + 1e-6) * 0.8
    with wave.open(path, "wb") as w: w.setnchannels(1); w.setsampwidth(2); w.setframerate(dp.SR); w.writeframes((x * 32767).astype(np.int16).tobytes())


def load(ck_path):
    ck = torch.load(ck_path, map_location="cpu"); cfg = ck["cfg"]
    m = CTM(n=cfg.get("n", 512), k_local=cfg.get("k_local", 16), g=cfg.get("g", 1.1), plastic=False, n_in=cfg.get("n_in", 48), n_fb=cfg.get("n_fb", 16), n_out=cfg.get("n_out", 64))
    m.load_state_dict(ck["model"], strict=False); v = Voice(m.n_out); v.load_state_dict(ck["voice"]); m.eval()
    st = ck["stats"]; sil = ((st["floor"] - st["mean"]) / st["std"])[None]; m.silence.copy_(sil[0])
    return m, v, st, sil


def test(ck_path, prompts):
    import online
    m, v, st, sil = load(ck_path); lm = listener(st); od = os.path.join(HERE, "pilot", "speak_out"); os.makedirs(od, exist_ok=True)
    for i, p in enumerate(prompts):
        q = online.hear(p, st, "piper", "x", 0)[0]
        out = speak(m, v, q, sil)
        heard = hear_back(out, st)
        path = os.path.join(od, f"{i:02d}.wav"); to_wav(out, st, path)
        print(f"you> {p}\nctm (spoken, {len(out)/100:.1f}s, a listener hears): {heard!r}   -> {path}", flush=True)


if __name__ == "__main__":
    import sys
    if sys.argv[1] == "train":
        ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--data", default="data_p13.pt"); ap.add_argument("--init", default=None)
        ap.add_argument("--minutes", type=float, default=60); ap.add_argument("--bs", type=int, default=16); ap.add_argument("--lr", type=float, default=2e-3)
        ap.add_argument("--threads", type=int, default=10); ap.add_argument("--eval_every", type=int, default=150); ap.add_argument("--feed_noise", type=float, default=0.3); ap.add_argument("--self_feed", type=float, default=0.0)
        ap.add_argument("--out", default="pilot/sp1.pt"); train(ap.parse_args())
    elif sys.argv[1] == "test":
        test(sys.argv[2], ["Hi!", "How are you?", "What is your name?", "What is two plus three?", "What comes after nine?", "Which is bigger, four or seven?", "Is six odd or even?", "Spell cat.", "Say hello.", "Good night."])
    elif sys.argv[1] == "say":
        test(sys.argv[2], [sys.argv[3]])
