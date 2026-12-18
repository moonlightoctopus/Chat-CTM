"""Piper kept loaded.  Run with the piper venv python.  stdin lines: '<id>\t<text>' -> writes <outdir>/<id>.wav (16 kHz mono) and prints 'ok <id>'.  Prints 'ready' once the voice is loaded."""
import sys, os, wave
import numpy as np
from scipy.signal import resample_poly
from piper import PiperVoice, SynthesisConfig

MODEL = os.environ.get("PIPER_MODEL", r"C:\Users\neilb\ctm_voice\en_US-lessac-medium.onnx")
outdir = sys.argv[1]; os.makedirs(outdir, exist_ok=True)
voice = PiperVoice.load(MODEL); sr = voice.config.sample_rate
list(voice.synthesize("warm up", SynthesisConfig()))                          # first call is slow: pay it now
print("ready", flush=True)
for line in sys.stdin:
    uid, _, text = line.rstrip("\n").partition("\t")
    ns = 0.667
    chunks = [c.audio_float_array for c in voice.synthesize(text, SynthesisConfig(length_scale=1.0, noise_scale=ns, noise_w_scale=min(1.0, ns + 0.15)))]
    x = np.concatenate(chunks) if chunks else np.zeros(sr // 5, np.float32)
    y = np.clip(resample_poly(x, 16000, sr), -1, 1); path = os.path.join(outdir, uid + ".wav")
    with wave.open(path + ".tmp", "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes((y * 32767).astype(np.int16).tobytes())
    os.replace(path + ".tmp", path); print("ok " + uid, flush=True)
