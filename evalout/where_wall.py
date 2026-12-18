"""Where do answers get lost?  intention (answer classifier) vs spelling with correct feedback vs free-running: python evalout/where_wall.py ckpt"""
import sys, random, torch
sys.path.insert(0, '.'); import stream as S_
torch.set_num_threads(4)
ck = torch.load(sys.argv[1], map_location='cpu'); cfg = dict(ck['cfg'], spont=0.0); st = ck['stats']; S_.STRIDE = 2; S_.S = 2; S_.LATENCY = 12
m = S_.build(cfg); m.load_state_dict(ck['model']); sil = ((st['floor'] - st['mean']) / st['std']); m.silence.copy_(sil)
tr, _ = S_.load_items('data_p16r.pt', ['v0', 'v1', 'v2'], 2); un, _ = S_.load_items('data_p16u.pt', ['v0'], 2)
ans = sorted({r for _, r, _ in tr}); tr0 = [x for x in tr]; random.Random(11).shuffle(tr0)
for nm, its in (('trained', tr0[:80]), ('unseen', un)):
    torch.manual_seed(1000); tf = aux_ok = first = n = 0
    with torch.no_grad():
        for i in range(0, len(its), 8):
            ss = [S_.make_stream([x], sil[None], 1, S_._Seq([x], i + j), splice=False) for j, x in enumerate(its[i:i + 8])]
            T = max(len(s[0]) for s in ss)
            M = torch.stack([torch.cat([s[0], sil.expand(T - len(s[0]), -1)]) for s in ss]); FB = torch.stack([torch.cat([s[1], torch.full((T - len(s[1]),), S_.NONE)]) for s in ss])
            m.train(); m.ckpt = False; out = m(M, FB); m.eval()
            for b, s in enumerate(ss):
                p0, pend, rend, reply, say = s[3][0]; n += 1
                ids = out[0][b, pend:rend].argmax(-1).tolist(); got = ''; prev = S_.QUIET
                for c in ids:
                    if c != S_.QUIET and c != prev: got += chr(c)
                    prev = c
                tf += got == reply; first += chr(int(out[0][b, pend + S_.LATENCY].argmax()) % 256) == reply[0]
                if reply in ans:
                    top = out[2][b, pend + S_.LATENCY - 6: pend + S_.LATENCY].softmax(-1).mean(0).argmax(); aux_ok += ans[int(top)] == reply
    ex, sim = S_.fitness_eval(m, its, sil[None], 'cpu', reps=2)
    print(f'{sys.argv[1]} | {nm}: intends the right answer {aux_ok / n:.2f} | first letter right {first / n:.2f} | spells it when fed the CORRECT letters {tf / n:.2f} | says it free-running {ex:.2f}')
