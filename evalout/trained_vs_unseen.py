"""free-running exact on 80 TRAINED phrasings vs the 80 unseen ones: python evalout/trained_vs_unseen.py ckpt"""
import sys, random, torch
sys.path.insert(0, '.'); import stream as S_
torch.set_num_threads(4)
ck = torch.load(sys.argv[1], map_location='cpu'); cfg = ck['cfg']; st = ck['stats']; S_.STRIDE = 2; S_.S = 2; S_.LATENCY = 12
m = S_.build(cfg); m.load_state_dict(ck['model']); sil = ((st['floor'] - st['mean']) / st['std']); m.silence.copy_(sil)
tr, _ = S_.load_items('data_p16r.pt', ['v0'], 2); un, _ = S_.load_items('data_p16u.pt', ['v0'], 2); random.Random(11).shuffle(tr)
for nm, its in (('trained phrasings', tr[:80]), ('unseen phrasings', un)):
    ex, sim = S_.fitness_eval(m, its, sil[None], 'cpu', reps=1); print(f'{sys.argv[1]} | {nm}: exact {ex:.3f} match {sim:.3f}')
