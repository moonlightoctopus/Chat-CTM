"""One realistic neural voice (Piper, en_US-lessac-medium) -> 16 kHz mono wavs.  Run with the piper venv:
   venv_piper python: gen_piper.py items.tsv outdir      (tsv: id <TAB> voice <TAB> rate <TAB> text)
`voice` is ignored (always the one voice); `rate` (SAPI-style -10..10) only nudges the speaking speed a little, like before."""
import sys, os, wave, time
import numpy as np
from scipy.signal import resample_poly
from piper import PiperVoice, SynthesisConfig

MODEL = os.environ.get("PIPER_MODEL", r"C:\Users\neilb\ctm_voice\en_US-lessac-medium.onnx")


def main(tsv, outdir):
    os.makedirs(outdir, exist_ok=True)
    voice = PiperVoice.load(MODEL)
    th = int(os.environ.get("PIPER_THREADS", "0"))                           # many renderers side by side: give each one thread (2.4x less CPU per sentence than the default pool)
    if th:
        import onnxruntime as ort
        so = ort.SessionOptions(); so.intra_op_num_threads = th; so.inter_op_num_threads = 1
        voice.session = ort.InferenceSession(MODEL, sess_options=so, providers=["CPUExecutionProvider"])
    sr = voice.config.sample_rate; t0 = time.time(); n = 0
    for line in open(tsv, encoding="utf8"):
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 4: continue
        uid, vname, rate, text = parts[0], parts[1], float(parts[2] or 0), parts[3]
        ns = float(vname.split(':')[1]) if ':' in vname else 0.667            # 'piper:0.8' -> noise scale (how differently it says it each time)
        path = os.path.join(outdir, uid + ".wav")
        if os.path.exists(path): continue
        chunks = [c.audio_float_array for c in voice.synthesize(text, SynthesisConfig(length_scale=max(0.6, 1.0 - 0.04 * rate), noise_scale=ns, noise_w_scale=min(1.0, ns + 0.15)))]
        x = np.concatenate(chunks) if chunks else np.zeros(sr // 5, np.float32)
        y = resample_poly(x, 16000, sr)
        y = np.clip(y, -1, 1)
        with wave.open(path + ".tmp", "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes((y * 32767).astype(np.int16).tobytes())
        os.replace(path + ".tmp", path); n += 1
        if n % 500 == 0: print(f"  {n} utterances, {time.time() - t0:.0f}s", flush=True)
    print(f"voice done: {n} new files in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
