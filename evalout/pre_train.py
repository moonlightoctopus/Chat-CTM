"""CPU PRE-TEST: can a speech area repeat words it never practised, with / without the listening memory?  The brain is FROZEN (features from pre_feats.py).
python evalout/pre_train.py feats.pt mem|none minutes [lr] [out.pt]"""
import difflib, random, sys, time, torch
import torch.nn as nn
import torch.nn.functional as F
sys.path.insert(0, ".")
from listen_mem import ListenMem, NONE

torch.set_num_threads(3); torch.manual_seed(1)
feats, variant, minutes = sys.argv[1], sys.argv[2], float(sys.argv[3]); lr = float(sys.argv[4]) if len(sys.argv) > 4 else 1.5e-3
D = torch.load(feats)
st = torch.load("pilot/nU3.pt", map_location="cpu")["stats"]; SIL = ((st["floor"] - st["mean"]) / st["std"]).float().reshape(-1)
QUIET, LAT, S = 256, 12, 2
words, say = D["words"], D["say"]
count = {}
for it in words:
    for w in it[3].split(): count[w] = count.get(w, 0) + 1
g = random.Random(8)
held = g.sample([it for it in words if len(it[3].split()) == 1 and count[it[3]] == 1], 500); hw = {it[3] for it in held}
train = [it for it in words if len(it[3].split()) == 1 and it[3] not in hw]                      # single words only: shorter, so the CPU gets many more steps
tests = {"500 unseen words": held, "40 unseen words (und_say)": [i for i in say if len(i[3].split()) == 1], "unseen word pairs": [i for i in say if len(i[3].split()) > 1],
         "practised (sample)": g.sample(train, 200)}


def batch(items):
    Ts = [len(i[0]) + LAT + len(i[3]) * S + 8 for i in items]; T = max(Ts); B = len(items)
    heard = torch.zeros(B, T, 768); p = torch.zeros(B, T, 256); mel = SIL.expand(B, T, 40).clone(); fb = torch.full((B, T), NONE); tg = torch.full((B, T), QUIET); w = torch.zeros(B, T)
    for b, (h, pr, m, reply) in enumerate(items):
        n = len(h); heard[b, :n] = h.float(); p[b, :n] = pr[:, :256].float(); mel[b, :n] = m.float()
        w[b, :n] = 0.1; w[b, n:Ts[b]] = 1.0
        for i, c in enumerate(reply.encode("latin1")):
            s0 = n + LAT + i * S; tg[b, s0:s0 + S - 1] = c; fb[b, s0 + 1:s0 + 1 + S] = c
    return heard, p, mel, fb, tg, w


class Speaker(nn.Module):
    def __init__(self, mem, hid, ptr=0):
        super().__init__()
        self.inp = nn.Linear(768 + 256 + 40, 128); self.fb = nn.Embedding(258, 32)
        self.gru = nn.GRU(160, hid, batch_first=True); self.out = nn.Linear(hid, 257)
        self.mem = ListenMem(768, hid, ptr=ptr) if mem else None

    def drive(self, heard, p, mel, fb):
        live = (fb == NONE) & (heard.abs().sum(-1) > 0)
        u = torch.tanh(self.inp(torch.cat([heard, 3 * p, mel - SIL], -1))) * live[..., None]
        return torch.cat([u, self.fb(fb)], -1)

    def forward(self, heard, p, mel, fb):
        h1, _ = self.gru(self.drive(heard, p, mel, fb)); o = self.out(h1)
        return o if self.mem is None else o + self.mem(mel, SIL, fb, heard, p, h1)


@torch.no_grad()
def free(m, items, bs=100):
    ex = []; sims = []; ex_out = []
    for s in range(0, len(items), bs):
        sub = items[s:s + bs]; heard, p, mel, fb, tg, w = batch(sub); B, T = fb.shape
        own = torch.full((B,), NONE); left = torch.zeros(B, dtype=torch.long); prev = torch.full((B,), QUIET); said = [[] for _ in range(B)]; h = None; ms = None
        for t in range(T):
            f = torch.where(left > 0, own, torch.full((B,), NONE)); left -= 1
            h1, h = m.gru(m.drive(heard[:, t:t + 1], p[:, t:t + 1], mel[:, t:t + 1], f[:, None]), h); o = m.out(h1[:, 0])
            if m.mem is not None: a, ms = m.mem.step(mel[:, t], SIL, f, heard[:, t], p[:, t], h1[:, 0], ms); o = o + a
            c = o.argmax(1); new = (c != QUIET) & (c != prev)
            for b in torch.nonzero(new).flatten().tolist():
                if len(sub[b][0]) <= t < len(sub[b][0]) + LAT + len(sub[b][3]) * S + 8: said[b].append(chr(int(c[b])))      # the same window the real scoring uses
            own = torch.where(new, c, own); left = torch.where(new, torch.full((B,), S), left); prev = c
        for b, it in enumerate(sub):
            got = "".join(said[b]); ex.append(got == it[3]); sims.append(difflib.SequenceMatcher(None, got, it[3]).ratio()); ex_out.append((it[3], got))
    return sum(ex) / len(ex), sum(sims) / len(sims), ex_out


if __name__ == "__main__":
    m = Speaker(variant != "none", 256, ptr=2 if variant == "ptr" else 0)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01)
    print(f"{variant}: {sum(x.numel() for x in m.parameters()) / 1e6:.2f}M weights, {len(train)} practice sentences, lr {lr}", flush=True)
    train.sort(key=lambda i: len(i[0])); BS = 32; blocks = [train[i:i + BS] for i in range(0, len(train), BS)]
    t0 = time.time(); it = 0; mark = 0.0; ep = []; acc = 0.0; n = 0
    while True:
        if not ep: ep = list(range(len(blocks))); g.shuffle(ep)
        heard, p, mel, fb, tg, w = batch(blocks[ep.pop()])
        el = (time.time() - t0) / 60
        for gr in opt.param_groups: gr["lr"] = lr * min(1.0, (it + 1) / 150) * (1.0 if el < 0.6 * minutes else max(0.15, 1 - (el - 0.6 * minutes) / (0.4 * minutes)))
        logits = m(heard, p, mel, fb)
        loss = (F.cross_entropy(logits.transpose(1, 2), tg, reduction="none") * w).sum() / (w * (tg != QUIET)).sum()
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); it += 1; acc += loss.item(); n += 1
        if el >= mark or el >= minutes:
            mark += max(2.0, minutes / 10)
            line = []
            for name, items in tests.items():
                if el < minutes and name not in ("500 unseen words", "practised (sample)"): continue
                e, s, out = free(m, items[:200] if el < minutes else items); line.append(f"{name}: exact {e:.3f} match {s:.3f}")
                if el >= minutes: print(f"FINAL {name}: exact {e:.3f} letter match {s:.3f} (n={len(items)})   e.g. " + " | ".join(f"{a}->{b}" for a, b in out[:8]), flush=True)
            print(f"it {it} [{el:.1f} min] loss {acc / n:.3f} | " + " | ".join(line), flush=True); acc = 0.0; n = 0
            if len(sys.argv) > 5: torch.save(m.state_dict(), sys.argv[5])
            if el >= minutes: break
    print("PRE DONE", flush=True)
