import sys, random, re, difflib, torch
sys.path.insert(0, '.'); import stream as S_
torch.set_num_threads(3)
ck = torch.load(sys.argv[1], map_location='cpu'); cfg = ck['cfg']; st = ck['stats']; S_.STRIDE = 2; S_.S = 2; S_.LATENCY = 12
m = S_.build(cfg); m.load_state_dict(ck['model']); sil = ((st['floor'] - st['mean']) / st['std']); m.silence.copy_(sil)
bank = S_.trim_bank('data_wordbank.pt', st, sil, ('w0', 'w1')); test = S_.trim_bank('data_wordbank.pt', st, sil, ('w2',))
S_.ECHO = dict(bank=bank, test=test, words=sorted(w for w in bank if w in test and w != 'say'), p=0, n=2)
es = S_.echo_testset(sil)
print('items', len(es), 'moments per item', sum(len(e[0]) for e in es) / len(es), [(e[2], e[1]) for e in es[118:123]])
d = torch.load('data_p16u.pt'); print('moments per unseen question', sum(len(x) for x in d['mels']) / len(d['mels']) / 2)
heard = []
with torch.no_grad():
    for it in es[:24] + es[120:132]:
        mel, fb, tg, wins = S_.make_stream([it], sil[None], 1, S_._Seq([it], 1), splice=False)
        m.train(); m.ckpt = False; hear = m(mel[None], fb[None])[1]; p0, pend, rend, reply, say = wins[0]
        ids = hear[0, p0:pend + 12].argmax(-1).tolist(); txt = ''; prev = None
        for c in ids:
            if c != prev and c < 256: txt += chr(c)
            prev = c
        heard.append((say, txt.strip()))
print('hearing on held-out echo items: letter match %.3f' % (sum(difflib.SequenceMatcher(None, g, s, autojunk=False).ratio() for s, g in heard) / len(heard)))
for s, g in heard[:8] + heard[24:28]: print(f'  {s!r:30s} heard {g!r}')
