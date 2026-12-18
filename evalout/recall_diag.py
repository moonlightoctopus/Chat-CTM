"""python evalout/recall_diag.py model.pt [n] : where does the recall memory look when it is asked?  For each test conversation: the moment of the told word's letters vs where the attention goes while the answer word is spoken."""
import sys, random, json, torch, torch.nn.functional as F
sys.path.insert(0, ".")
import stream as S_
torch.set_num_threads(6)
ck = torch.load(sys.argv[1], map_location="cpu"); n = int(sys.argv[2]) if len(sys.argv) > 2 else 40
st = ck["stats"]; S_.STRIDE = 2; S_.S = 2; S_.LATENCY = 12
sil = (st["floor"] - st["mean"]) / st["std"]
m = S_.build(ck["cfg"]); m.load_state_dict(ck["model"]); m.eval(); m.silence.copy_(sil)
assert getattr(m.listen, "recall", False), "no recall memory in this model"
rc = S_.load_items_norm("data_recall_test.pt", ["v0"], 2, st); pairs = [(rc[i], rc[i + 1]) for i in range(0, len(rc), 2)]
S_.RECALL = dict(pairs=pairs, p=1.0); S_.RECALL["asked"] = {q[2] for _, q in pairs}
cap = []; orig = F.scaled_dot_product_attention
def spy(q, k, v, attn_mask=None, **kw):
    cap.append((q.detach(), k.detach(), attn_mask)); return orig(q, k, v, attn_mask=attn_mask, **kw)
F.scaled_dot_product_attention = spy
near_mass = []; peak_err = []; rows = []; random.seed(4); hit = tot = 0; dist = []; exact = 0
for told, asked in random.sample(pairs, min(n, len(pairs))):
    mel, fb, tg, wins = S_.make_stream([told], sil[None], 2, S_._Seq([told, asked], 1), splice=False)
    cap.clear()
    with torch.no_grad(): m(mel[None], fb[None])
    q, k, mask = cap[-1]                                               # recall call: q (1,1,T,dh) k (1,1,T+1,dh) mask (1,1,T,T+1)
    sc = (q[0, 0] @ k[0, 0].transpose(0, 1)) / (q.shape[-1] ** 0.5); sc = sc.masked_fill(~mask[0, 0], float("-inf")); a = sc.softmax(-1)
    (p0, pend, rend, reply, say), (q0, qend, _, _, _) = wins[0], wins[1]
    wins1 = wins[1]; p1, pend1, rend1, reply1, say1 = wins1
    told_span = (p0, pend)                                              # moments of the told sentence
    ans = list(range(pend1 + S_.LATENCY, min(rend1, a.shape[0])))
    if not ans: continue
    att = a[ans]                                                        # (moments of the answer, T+1)
    where = att.argmax(-1) - 1                                          # entry s+1 is moment s; -1 = the empty slot
    inside = ((where >= p0) & (where < pend)).float().mean().item()
    mass = att[:, 1 + p0:1 + pend].sum(-1).mean().item()
    hit += inside; tot += 1; dist.append(mass)
    rb, rt, sp = S_._recall_rows([wins], mel.shape[0])
    for t_, spot in zip(rt.tolist(), sp.tolist()):
        w_ = a[t_]; pos = torch.arange(len(w_)).float() - 1.0
        near_mass.append(float(w_[(pos - spot).abs() <= 4].sum())); peak_err.append(abs(float(pos[w_.argmax()]) - spot))
    if len(rows) < 6: rows.append((say, say1, reply1, round(inside, 2), round(mass, 2)))
print("memory looks INSIDE the told sentence (argmax):  %.3f of answer moments | attention mass on it: %.3f (n=%d; chance ~ %.2f)" % (hit / tot, sum(dist) / tot, tot, 0.3))
for r in rows: print("  told '%s' | asked '%s' -> '%s' | looked inside told: %s, mass %s" % r)
print("at the moment each reply letter is spoken (%d letters of reply words not in the question): attention mass within 4 moments of that letter's place in the told sentence: %.3f | peak is %.1f moments away on average (told sentence is ~%d moments long; chance would be ~%.1f away)" % (len(near_mass), sum(near_mass) / max(1, len(near_mass)), sum(peak_err) / max(1, len(peak_err)), 60, 20))