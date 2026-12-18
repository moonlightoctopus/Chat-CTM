"""PRE-TEST for a HEARING AREA (2026-12-07).  python evalout/hear_pre.py feats.pt variant minutes
variant: linear = today's hearing head, trained on (same data, same time: the control)
         area   = a causal recurrent hearing area on [what the brain gives the head, the sound] added to the head (zero at start)
         sound  = the same area but fed the sound only (does the brain add anything?)"""
import difflib, random, sys, time, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(int(__import__("os").environ.get("NT", "5")))
torch.manual_seed(0); random.seed(0)
d = torch.load(sys.argv[1], map_location="cpu"); variant = sys.argv[2]; minutes = float(sys.argv[3]); sil = d["sil"]
FILL = {"the", "is", "a", "and", "you", "have", "your", "name", "like", "i", "my", "what", "who", "has", "do", "does", "color", "yes", "no", "say"}


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(768, 257); self.lin.weight.data.copy_(d["head_w"]); self.lin.bias.data.copy_(d["head_b"])
        if variant != "linear":
            self.pin = nn.Linear(768, 128) if variant == "area" else None
            self.snd = nn.Conv1d(40, 128, 5)
            self.gru = nn.GRU(256 if variant == "area" else 128, 384, num_layers=2, batch_first=True)
            self.out = nn.Linear(384, 257); nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, heard, mel):
        y = self.lin(heard)
        if variant == "linear": return y
        s = torch.tanh(self.snd(F.pad((mel - sil).transpose(1, 2), (4, 0)))).transpose(1, 2)      # causal
        u = torch.cat([torch.tanh(self.pin(heard)), s], -1) if self.pin is not None else s
        return y + self.out(self.gru(u)[0])


def batch(items):
    T = max(len(x[0]) for x in items)
    H = torch.zeros(len(items), T, 768); M = sil.expand(len(items), T, 40).clone()
    for i, x in enumerate(items): H[i, :len(x[0])] = x[0].float(); M[i, :len(x[1])] = x[1].float()
    return H, M, [len(x[0]) for x in items]


def score(m, items):
    sim = []; got = []; m.eval()
    with torch.no_grad():
        for s in range(0, len(items), 32):
            part = items[s:s + 32]; H, M, L = batch(part); P = m(H, M).argmax(-1)
            for i, x in enumerate(part):
                hs, pv = [], None
                for c in P[i, :L[i]].tolist():
                    if c != pv and c < 256: hs.append(chr(c))
                    pv = c
                hs = "".join(hs); say, reply = x[2], x[3]
                sim.append(difflib.SequenceMatcher(None, hs, say).ratio())
                got += [w in hs.split() for w in reply.split() if w not in FILL]
    m.train()
    return sum(sim) / len(sim), sum(got) / max(1, len(got))


train = d["sets"]["und2"] + d["sets"]["words"]; random.Random(1).shuffle(train)
tests = {k: d["sets"][k] for k in ("farcol", "farwho", "familiar")}
tests["practised"] = train[:200]
m = Head()
opt = torch.optim.AdamW([{"params": m.lin.parameters(), "lr": 3e-4}, {"params": [p for n, p in m.named_parameters() if not n.startswith("lin.")], "lr": 2e-3}], weight_decay=0.01)
buckets = sorted(range(len(train)), key=lambda i: len(train[i][0])); B = 32
batches = [buckets[i:i + B] for i in range(0, len(buckets), B)]
t0 = time.time(); it = 0; nxt = 0.0; order = []
while True:
    el = (time.time() - t0) / 60
    if el >= nxt or el >= minutes:
        print(f"{variant} it {it} [{el:.1f} min] " + " | ".join(f"{k}: letters {a:.3f} word {b:.3f}" for k, (a, b) in ((k, score(m, v)) for k, v in tests.items())), flush=True)
        nxt += max(5.0, minutes / 8)
        if el >= minutes: break
    if not order: order = list(range(len(batches))); random.shuffle(order)
    part = [train[i] for i in batches[order.pop()]]; H, M, L = batch(part)
    tg = [torch.tensor([ord(c) for c in x[2] if ord(c) < 256]) for x in part]
    lp = m(H, M).log_softmax(-1).transpose(0, 1)
    loss = F.ctc_loss(lp, torch.cat(tg), torch.tensor(L), torch.tensor([len(t) for t in tg]), blank=256, zero_infinity=True)
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); it += 1
torch.save(m.state_dict(), sys.argv[1].replace(".pt", f"_{variant}.pt"))
print("PRE DONE", variant, flush=True)
