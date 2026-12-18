"""Where does the listening memory look while the model speaks?  (teacher forced; 'clock' = sound moments since the question began)
python evalout/attn_look.py model nM1.pt      |      python evalout/attn_look.py pre feats.pt pre_mem.pt"""
import json, sys, torch
sys.path.insert(0, "."); sys.path.insert(0, "evalout")
torch.set_num_threads(3)


def show(mem, reply, T_letters, fb_len):
    att, clock = mem.last_att[0], mem.last_clock[0]                      # (heads, t, s)
    nsound = int(clock.max()) + 1
    for h in range(att.shape[0]):
        row = []
        for t in T_letters:
            w = att[h, t]; j = int(w.argmax()); row.append(("-" if j == 0 else f"{int(clock[j])}") + f"({float(w[j]):.2f})")
        print(f"     head {h} looks at clock: " + " ".join(row))
    print(f"     (word '{reply}', the sound is {nsound} moments long)")


if sys.argv[1] == "model":
    import stream as S_
    ck = torch.load(sys.argv[2], map_location="cpu"); cfg = ck["cfg"]; st = ck["stats"]; S_.STRIDE = 2; S_.S = 2; S_.LATENCY = 12
    m = S_.build(cfg); m.load_state_dict(ck["model"]); m.eval(); m.spont = 0.0; sil = (st["floor"] - st["mean"]) / st["std"]; m.silence.copy_(sil); m.listen.keep = True
    its = S_.load_items_norm("data_und_say.pt", ["v0"], 2, st)
    for it in [i for i in its if i[1] in ("boat", "february", "human", "egypt")][:4]:
        mel, fb, tg, wins = S_.make_stream([it], sil[None], 1, S_._Seq([it], 3), splice=False)
        with torch.no_grad(): m(mel[None], fb[None])
        letters = [t for t in range(len(tg)) if int(tg[t]) != S_.QUIET]
        print(f"  {it[2]!r}"); show(m.listen, it[1], letters, len(fb))
else:
    feats, state = sys.argv[2], sys.argv[3]; sys.argv = [sys.argv[0], feats, "mem", "0"]
    import pre_train as P
    m = P.Speaker(True, 256); m.load_state_dict(torch.load(state)); m.eval(); m.mem.keep = True
    for it in [i for i in P.tests["500 unseen words"] if len(i[3]) >= 7][:4]:
        heard, p, mel, fb, tg, w = P.batch([it])
        with torch.no_grad(): m(heard, p, mel, fb)
        letters = [t for t in range(tg.shape[1]) if int(tg[0, t]) != P.QUIET]
        print(f"  say {it[3]!r}"); show(m.mem, it[3], letters, fb.shape[1])
