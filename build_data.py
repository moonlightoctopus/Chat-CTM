"""Build a speech dataset.   python build_data.py --backend espeak --pairs chat.jsonl --out data.pt
chat.jsonl: one {"prompt": "...", "reply": "..."} per line (lowercased, ascii).  --toy uses the scripted toy set."""
import argparse, json, re
import data_pipeline as dp
from toy_chat import toy_pairs

ap = argparse.ArgumentParser()
ap.add_argument("--backend", default="espeak", choices=["espeak", "sapi", "piper"])
ap.add_argument("--pairs"); ap.add_argument("--toy", action="store_true"); ap.add_argument("--synth", action="store_true"); ap.add_argument("--synth2", action="store_true"); ap.add_argument("--synth3", action="store_true"); ap.add_argument("--synth4", action="store_true"); ap.add_argument("--synth5", action="store_true"); ap.add_argument("--synth6", action="store_true"); ap.add_argument("--words", action="store_true", help="isolated words (prompt = reply = the word) for the hearing stage")
ap.add_argument("--mod", default=None, help="any generator module with synth_pairs() (e.g. chat_synth11)"); ap.add_argument("--out", default="data.pt"); ap.add_argument("--wavs", default="wav")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--one_voice", action="store_true", help="only the first voice (d0)"); ap.add_argument("--renderings", type=int, default=0, help="piper: this many different renderings of every sentence by the SAME voice (natural variation), tags v0..")
ap.add_argument("--many", action="store_true", help="espeak: 4 extra voices (pitch/speed/accent) for more speaker variety")
a = ap.parse_args()

clean = lambda s: re.sub(r"[^a-z0-9 ,.'?!-]", "", s.lower()).strip()
if a.words and a.mod:
    import importlib, re as _re; _sp = importlib.import_module(a.mod).synth_pairs
    pairs = [(w, w) for w in sorted({w for q, r in _sp() for w in _re.findall(r"[a-z0-9']+", (q + ' ' + r).lower())})]
elif a.mod:
    import importlib; pairs = importlib.import_module(a.mod).synth_pairs()
elif a.words:
    if a.synth6:
        from chat_synth6 import synth_pairs
    elif a.synth5:
        from chat_synth5 import synth_pairs
    elif a.synth4:
        from chat_synth4 import synth_pairs
    else:
        from chat_synth3 import synth_pairs
    vocab = sorted({w for q, r in synth_pairs() for w in re.findall(r"[a-z0-9']+", (q + ' ' + r).lower())})
    pairs = [(w, w) for w in vocab]
elif a.toy:
    pairs = toy_pairs()
elif a.synth6:
    from chat_synth6 import synth_pairs
    pairs = synth_pairs()
elif a.synth5:
    from chat_synth5 import synth_pairs
    pairs = synth_pairs()
elif a.synth4:
    from chat_synth4 import synth_pairs
    pairs = synth_pairs()
elif a.synth3:
    from chat_synth3 import synth_pairs
    pairs = synth_pairs()
elif a.synth2:
    from chat_synth2 import synth_pairs
    pairs = synth_pairs()
elif a.synth:
    from chat_synth import synth_pairs
    pairs = synth_pairs()
else:
    pairs = [(clean(j["prompt"]), clean(j["reply"])) for j in map(json.loads, open(a.pairs, encoding="utf8"))]
if a.limit: pairs = pairs[: a.limit]

if a.backend == "piper" and a.renderings:
    import random as _r; _g = _r.Random(5)
    V = [dict(voice=f"piper:{_g.uniform(0.45, 0.95):.2f}", rate=round(_g.uniform(-2.5, 2.5), 2), tag=f"v{i}") for i in range(a.renderings)]
elif a.backend == "piper":                     # one voice; speeds only (d0 normal, dslow, dfast)
    V = [dict(voice="piper", rate=0, tag="d0"), dict(voice="piper", rate=-4, tag="dslow"), dict(voice="piper", rate=4, tag="dfast")]
elif a.backend == "espeak":      # open-source TTS; three speeds + a second accent = held-out 'dfast' variant
    V = [dict(voice="en-us", rate=150, tag="d0"), dict(voice="en-us", rate=125, tag="dslow"),
         dict(voice="en-gb", rate=150, pitch=60, tag="z0"), dict(voice="en-us", rate=185, tag="dfast")]
    if a.many:
        V += [dict(voice="en-us", rate=140, pitch=25, tag="p1"), dict(voice="en-us", rate=165, pitch=80, tag="p2"),
              dict(voice="en-gb", rate=125, pitch=35, tag="g2"), dict(voice="en-us", rate=205, pitch=55, tag="p3")]
else:
    V = [dict(voice="Microsoft David Desktop", rate=0, tag="d0"), dict(voice="Microsoft David Desktop", rate=-2, tag="dslow"),
         dict(voice="Microsoft Zira Desktop", rate=0, tag="z0"), dict(voice="Microsoft Zira Desktop", rate=-2, tag="zslow"),
         dict(voice="Microsoft Zira Desktop", rate=2, tag="zfast"), dict(voice="Microsoft David Desktop", rate=2, tag="dfast")]
if a.one_voice: V = V[:1]
dp.build(pairs, a.out, a.wavs, a.backend, V)
