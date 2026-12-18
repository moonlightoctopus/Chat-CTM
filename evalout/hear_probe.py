"""How well does a model HEAR words?  greedy CTC decode of its hearing head: python evalout/hear_probe.py ckpt data tag [n]"""
import sys, random, re, difflib, torch
sys.path.insert(0, '.')
import stream as S_
torch.set_num_threads(3)
ck = torch.load(sys.argv[1], map_location='cpu'); cfg = ck['cfg']; st = ck['stats']; stride = cfg.get('stride', 1)
S_.STRIDE = stride
if stride > 1: S_.S = max(2, 4 // stride)
S_.LATENCY = 24 // stride
m = S_.build(cfg); m.load_state_dict(ck['model']); sil = ((st['floor'] - st['mean']) / st['std']); m.silence.copy_(sil)
d = torch.load(sys.argv[2]); pool = lambda x: torch.nn.functional.avg_pool1d(x.T[None], stride, stride, ceil_mode=True)[0].T
clean = lambda s: re.sub(r"\s+", " ", re.sub(r"[^a-z' ]", " ", s.lower())).strip()
its = [(pool((mm.float() - st['mean']) / st['std']), me['reply'], clean(me['prompt'])) for mm, me in zip(d['mels'], d['meta']) if me['tag'] == sys.argv[3]]
random.Random(0).shuffle(its); its = its[:int(sys.argv[4]) if len(sys.argv) > 4 else 80]
torch.manual_seed(0); res = []
with torch.no_grad():
    for i in range(0, len(its), 6):
        ss = [S_.make_stream([x], sil[None], 1, S_._Seq([x], i + j), splice=False) for j, x in enumerate(its[i:i + 6])]
        T = max(len(s[0]) for s in ss)
        M = torch.stack([torch.cat([s[0], sil.expand(T - len(s[0]), -1)]) for s in ss]); FB = torch.stack([torch.cat([s[1], torch.full((T - len(s[1]),), S_.NONE)]) for s in ss])
        m.train(); m.ckpt = False; out = m(M, FB); hear = out[1]
        for b, s in enumerate(ss):
            p0, pend, rend, reply, say = s[3][0]
            ids = hear[b, p0:min(pend + 12, T)].argmax(-1).tolist(); txt = ''; prev = None
            for c in ids:
                if c != prev and c < 256: txt += chr(c)
                prev = c
            res.append((say, clean(txt)))
cer = []; wh = wn = 0
for say, got in res:
    sm = difflib.SequenceMatcher(None, got, say, autojunk=False); cer.append(sm.ratio())
    gw = got.split(); sw = say.split(); wn += len(sw); wh += sum(b.size for b in difflib.SequenceMatcher(None, gw, sw, autojunk=False).get_matching_blocks())
print(f"{sys.argv[2]} [{sys.argv[3]}] n={len(res)}: letter match {sum(cer)/len(cer):.3f} | words heard exactly {wh/wn:.3f} ({wh}/{wn})")
for say, got in res[:6]: print(f"   said {say[:60]!r}\n   heard {got[:60]!r}")
