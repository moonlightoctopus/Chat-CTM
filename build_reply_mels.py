"""Piper wavs of the replies (gen_piper.py, speech_out/replies.tsv) -> speech_out/reply_mels.pt : {reply text: raw log-mel (frames, 40) float16, 10 ms steps, same front end as the questions}.
Normalisation and the model's frame rate are applied at training time (stream.py --talk)."""
import json, os, sys, torch
from data_pipeline import logmel
ids = json.load(open("speech_out/reply_ids.json", encoding="utf8"))
out, miss = {}, 0
for text, uid in ids.items():
    p = os.path.join("speech_out/wavs", uid + ".wav")
    if not os.path.exists(p): miss += 1; continue
    out[text] = torch.from_numpy(logmel(p)).half()
torch.save(out, "speech_out/reply_mels.pt")
L = [len(v) for v in out.values()]
print(f"{len(out)} replies with sound ({miss} missing); frames/reply: min {min(L)} median {sorted(L)[len(L)//2]} max {max(L)} (10 ms steps)")
