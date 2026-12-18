"""text -> speech (TTS) -> 'cochlea' (log-mel, 10 ms steps).  The network never sees tokens, only this stream.

Backends:  sapi   (Windows built-in voices, local testing)
           piper  (one realistic neural voice; see gen_piper.py)
           espeak (espeak-ng, open source, for Kaggle/Linux:  apt-get install -y espeak-ng)
"""
import json, os, subprocess, sys, wave, math
import numpy as np
import torch
from chat_synth2 import speakable

SR, N_FFT, HOP, N_MEL = 16000, 400, 160, 40          # 25 ms window, 10 ms step


def _mel_fb():
    def hz2mel(f): return 2595 * np.log10(1 + f / 700)
    def mel2hz(m): return 700 * (10 ** (m / 2595) - 1)
    pts = mel2hz(np.linspace(hz2mel(60), hz2mel(SR / 2), N_MEL + 2))
    bins = np.fft.rfftfreq(N_FFT, 1 / SR)
    fb = np.zeros((N_MEL, len(bins)), np.float32)
    for i in range(N_MEL):
        lo, c, hi = pts[i], pts[i + 1], pts[i + 2]
        fb[i] = np.clip(np.minimum((bins - lo) / (c - lo), (hi - bins) / (hi - c)), 0, None)
    return fb
_FB = _mel_fb()


def logmel(path):
    with wave.open(path) as w:
        assert w.getframerate() == SR and w.getnchannels() == 1
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    x = np.concatenate([x, np.zeros(SR // 5, np.float32)])           # 200 ms of trailing silence
    n = 1 + (len(x) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n)[:, None]
    spec = np.abs(np.fft.rfft(x[idx] * np.hanning(N_FFT), axis=1)) ** 2
    return np.log(spec @ _FB.T + 1e-6).astype(np.float32)             # (frames, N_MEL)


def synth(items, outdir, backend):
    """items: list of dict(id, text, voice, rate). Writes outdir/<id>.wav"""
    os.makedirs(outdir, exist_ok=True)
    if backend == "sapi":
        tsv = os.path.join(outdir, "_items.tsv")
        with open(tsv, "w", encoding="utf8") as f:
            for it in items:
                f.write(f"{it['id']}\t{it['voice']}\t{it['rate']}\t{it['text']}\n")
        ps1 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gen_sapi.ps1")
        subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", ps1, tsv, outdir], check=True)
    elif backend == "piper":                                                # one realistic neural voice (Piper), run in its own venv
        tsv = os.path.join(outdir, "_items.tsv")
        with open(tsv, "w", encoding="utf8") as f:
            for it in items: f.write(f"{it['id']}\t{it['voice']}\t{it['rate']}\t{it['text']}\n")
        py = os.environ.get("PIPER_PY", os.path.join(os.path.expanduser("~"), "venv_piper", "Scripts", "python.exe"))
        subprocess.run([py, os.path.join(os.path.dirname(os.path.abspath(__file__)), "gen_piper.py"), tsv, outdir], check=True)
    elif backend == "espeak":
        for it in items:
            p = os.path.join(outdir, it["id"] + ".wav")
            if os.path.exists(p): continue
            tmp = p + ".tmp.wav"
            subprocess.run(["espeak-ng", "-v", it["voice"], "-s", str(it["rate"]), "-p", str(it.get("pitch", 50)),
                            "-w", tmp, it["text"]], check=True)
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", tmp, "-ar", "16000", "-ac", "1", p], check=True)
            os.remove(tmp)
    else:
        raise ValueError(backend)


def build(pairs, out_pt, wav_dir, backend, variants):
    """pairs: [(prompt, reply)]. variants: list of dict(voice, rate, tag). Output: torch file with mels + replies."""
    items, meta = [], []
    for pi, (q, a) in enumerate(pairs):
        for v in variants:
            uid = f"p{pi}_{v['tag']}"
            items.append(dict(id=uid, text=speakable(q), voice=v["voice"], rate=v["rate"], pitch=v.get("pitch", 50)))
            meta.append(dict(id=uid, pair=pi, tag=v["tag"], reply=a, prompt=q))
    synth(items, wav_dir, backend)
    mels = [torch.from_numpy(logmel(os.path.join(wav_dir, m["id"] + ".wav"))) for m in meta]
    allm = torch.cat(mels)
    stats = dict(mean=allm.mean(0), std=allm.std(0) + 1e-3, floor=allm.min(0).values)
    torch.save(dict(mels=[m.half() for m in mels], meta=meta, stats=stats), out_pt)
    lens = torch.tensor([len(m) for m in mels]).float()
    print(f"{len(mels)} utterances, frames mean {lens.mean():.0f} max {lens.max():.0f} -> {out_pt}")
