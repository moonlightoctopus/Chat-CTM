"""echo on TRAINED renderings vs the held-out one, free-running, plus the first letter alone: python evalout/echo_eval.py ckpt"""
import sys, random, torch
sys.path.insert(0, '.'); import stream as S_
torch.set_num_threads(3)
ck = torch.load(sys.argv[1], map_location='cpu'); cfg = ck['cfg']; st = ck['stats']; S_.STRIDE = 2; S_.S = 2; S_.LATENCY = 12
m = S_.build(cfg); m.load_state_dict(ck['model']); sil = ((st['floor'] - st['mean']) / st['std']); m.silence.copy_(sil)
bank = S_.trim_bank('data_wordbank.pt', st, sil, ('w0', 'w1')); test = S_.trim_bank('data_wordbank.pt', st, sil, ('w2',))
S_.ECHO = dict(bank=bank, test=test, words=sorted(w for w in bank if w in test and w != 'say'), p=0, n=2)
for nm, b in (('trained renderings', bank), ('held-out rendering', test)):
    r = random.Random(5); torch.manual_seed(5); its = [S_.echo_item(r, sil, b, 1, n=1) for _ in range(120)]
    ex, sim = S_.fitness_eval(m, its, sil[None], 'cpu', reps=1)
    first = tot = 0
    with torch.no_grad():
        for it in its[:48]:
            mel, fb, tg, wins = S_.make_stream([it], sil[None], 1, S_._Seq([it], 2), splice=False)
            m.train(); m.ckpt = False; logits = m(mel[None], fb[None])[0][0]; m.eval()
            p0, pend, rend, reply, say = wins[0]; first += chr(int(logits[pend + S_.LATENCY].argmax()) % 256) == reply[0]; tot += 1
    print(f'echo single word, {nm}: free-running exact {ex:.3f} match {sim:.3f} | first letter right (teacher-forced) {first / tot:.2f}')
