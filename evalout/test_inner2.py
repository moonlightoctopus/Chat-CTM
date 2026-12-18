import sys, json, torch
sys.path.insert(0, ".")
import stream as S_
torch.set_num_threads(6)
S_.COT_MAP.update(json.load(open("cot_map_t4r.json"))); S_.STRIDE = 2; S_.S = 2; S_.LATENCY = 12
ck = torch.load("pilot/nU2.pt", map_location="cpu"); cfg = ck["cfg"]; st = ck["stats"]; sil = ((st["floor"] - st["mean"]) / st["std"])
its = S_.load_items_norm("data_und_say.pt", ["v0"], 2, st)[:2]
mel, fb, tg, wins = S_.make_stream(its, sil[None], 2, S_._Seq(its, 3), splice=False); mel, fb = mel[None], fb[None]
for inner in (0, 1):
    m = S_.build(dict(cfg, pipe_inner=inner, spont=0.0)); m.load_state_dict(ck["model"], strict=False); m.eval(); m.spont = 0.0
    if inner: torch.manual_seed(1); torch.nn.init.normal_(m.inner.weight, 0, 0.5)
    with torch.no_grad():
        f = m(mel, fb)[0]; x, h = m.zero_state(1, mel); out = []
        for t in range(mel.shape[1]): x, h = m.step(x, h, mel[:, t], fb[:, t]); out.append(m.speak_logits(x))
        s = torch.stack(out, 1)
    d = (s - f).abs()
    print(f"inner={inner}: T={mel.shape[1]} | max logit diff {float(d.max()):.4f} mean {float(d.mean()):.5f} | same letter at {float((s.argmax(-1) == f.argmax(-1)).float().mean()):.4f} of moments")
