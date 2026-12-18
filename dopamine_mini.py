"""dopamine_mini.py - test bed (2026-12-11, BRAIN.md "emotions / dopamine"): can REWARD from a SEPARATE model teach a skill that is never taught directly?
Uses recall_isolated.py (the miniature: made-up spoken names, the speaker must say "your name is <name>" from memory of an earlier turn).
  python dopamine_mini.py A                       phase A (childhood): learn everything EXCEPT the spelling of the name (no loss on those letters) -> A.pt
  python dopamine_mini.py B --arm none|dopa|oracle   phase B from A.pt:
       none    keep doing phase A (the floor: the spelling is never taught, nothing rewards it)
       dopa    trial and error: it speaks freely (sampling), a SEPARATE small network (the dopamine model, own weights, trained by its own loss on what the
               'teacher' says after each try) says how good each letter was; the speaker is pushed toward letters with more dopamine than usual
       oracle  the same but the reward is read straight off the truth (the ceiling for this method)
The speaker never sees the right letters of the name as a target.  It can only find out by trying and getting dopamine."""
import argparse, math, random, sys, time
import torch, torch.nn as nn, torch.nn.functional as F
import recall_isolated as R
from recall_isolated import V, ALPHA, sid, Brain, batch, conversation, names, templates, loss_fn

NP = 6                                                           # name positions scored (names are 3-5 letters; position 5 should be 'nothing')


class Dopamine(nn.Module):
    """A separate network.  For each letter position: what the name was (told) and what was said -> how good was this letter (0..1).  Own weights, own loss."""
    def __init__(s, d=24):
        super().__init__(); s.e = nn.Embedding(V, d); s.f = nn.Sequential(nn.Linear(3 * d, 48), nn.ReLU(), nn.Linear(48, 1))
    def forward(s, told, said):                                  # (B,NP) ids each
        a, b = s.e(told), s.e(said); return s.f(torch.cat([a, b, a * b], -1))[..., 0]


def own_signals(said, lp, cp, convs, wa, wh):
    """dopamine from the brain's OWN signals for each name letter it said:  agreement = how much its ear (at the places its memory looks) heard that letter;
    confidence = how sure it was when it said it (HACKABLE: a model can raise it by becoming stubborn, whatever the truth).  Positions it did not speak: neutral (0.5)."""
    B = len(convs); r = torch.full((B, NP), 0.5)
    for b, c in enumerate(convs):
        ts = (said[b] > 0).nonzero()[:, 0].tolist()[c["off"]:c["off"] + NP]
        for i, t in enumerate(ts):
            agree = cp[b, t, said[b, t]].item() if cp is not None else 0.5; conf = lp[b, t].exp().item()
            r[b, i] = (wa * agree + wh * conf) / max(wa + wh, 1e-6)
    return r


def name_tensor(convs):
    return torch.tensor([[sid(ch) for ch in c["name"]] + [0] * (NP - len(c["name"])) for c in convs])


def said_name(said, convs):                                      # letters it spoke in the name positions of its answer
    out = torch.zeros(len(convs), NP, dtype=torch.long)
    for b, c in enumerate(convs):
        seq = said[b][said[b] > 0].tolist()[c["off"]:c["off"] + NP]; out[b, :len(seq)] = torch.tensor(seq, dtype=torch.long)
    return out


@torch.no_grad()
def eval_names(m, test, tm, dev, n=200):
    m.eval(); rng = random.Random(9); whole = 0; letters = 0; tot = 0
    for i in range(0, n, 50):
        convs = [conversation(nm, rng, tm, rng.random() < 0.3) for nm in test[i:i + 50]]
        mel = batch(convs, tm, dev)[0]; said = m(mel, None)[3].cpu(); got = said_name(said, convs); told = name_tensor(convs)
        whole += (got == told).all(1).sum().item(); letters += (got == told)[told > 0].sum().item(); tot += (told > 0).sum().item()
    m.train(); return whole / n, letters / tot


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("phase", choices=["A", "B"]); ap.add_argument("--arm", default="none", choices=["none", "dopa", "oracle", "self", "mix"])
    ap.add_argument("--steps", type=int, default=0); ap.add_argument("--bs", type=int, default=24); ap.add_argument("--threads", type=int, default=4); ap.add_argument("--lr", type=float, default=0); ap.add_argument("--temp", type=float, default=1.0); ap.add_argument("--wa", type=float, default=1.0, help="mix: weight of ear+memory agreement"); ap.add_argument("--wh", type=float, default=0.0, help="mix: weight of the HACKABLE confidence signal"); ap.add_argument("--name", default=""); ap.add_argument("--tries", type=int, default=1, help="attempts per conversation: with more than 1, a letter is compared with the OTHER attempts at the same spot (songbird dopamine: better or worse than usual for THIS syllable)"); ap.add_argument("--lam", type=float, default=1.0, help="FEAR OF LOSS: a worse-than-usual outcome counts this many times as much as a better-than-usual one"); ap.add_argument("--gain", type=float, default=1.0, help="control for --lam: every outcome counts this much more, no asymmetry"); ap.add_argument("--nogo", action="store_true", help="opponent pathway: worse-than-usual outcomes teach ONLY a separate 'do not say that' head; better-than-usual ones teach the rest"); ap.add_argument("--seed", type=int, default=0, help="phase B: another draw of the data and the tries")
    a = ap.parse_args(); torch.set_num_threads(a.threads); dev = "cpu"; tm = templates()
    train, test = names(3000, 1), names(400, 2); test = [x for x in test if x not in set(train)][:200]
    torch.manual_seed(3 + a.seed); rng = random.Random(11 if a.phase == "A" else 12 + a.seed)
    m = Brain(True).to(dev); t0 = time.time()
    if a.phase == "B": m.load_state_dict(torch.load("A.pt")); m.temp = a.temp
    steps = a.steps or (300 if a.phase == "A" else 300); lr = a.lr or (3e-3 if a.phase == "A" else 1e-3)
    if a.nogo:
        m.nogo = nn.Linear(m.cell.hidden_size, V); nn.init.zeros_(m.nogo.weight); nn.init.zeros_(m.nogo.bias)        # nothing forbidden at first
    opt = torch.optim.AdamW([dict(params=[p for n, p in m.named_parameters() if not n.startswith("nogo")], mult=1.0), dict(params=[p for n, p in m.named_parameters() if n.startswith("nogo")], mult=5.0)], lr=lr, weight_decay=1e-4)
    D = Dopamine(); dopt = torch.optim.Adam(D.parameters(), lr=3e-3); base = torch.full((NP,), 0.0)
    for it in range(1, steps + 1):
        for g in opt.param_groups: g["lr"] = g.get("mult", 1.0) * lr * min(1.0, it / 30) * (0.5 + 0.5 * math.cos(math.pi * it / steps))
        convs = [conversation(rng.choice(train), rng, tm, rng.random() < 0.3) for _ in range(a.bs)]
        loss, ce, look = loss_fn(m, convs, tm, dev, hide_name=True); pg = torch.zeros(()); rr = 0.0
        if a.phase == "B" and a.arm != "none":
            tried = convs if a.tries == 1 else [c for c in convs[:a.bs // a.tries] for _ in range(a.tries)]      # same number of attempts in all, on fewer conversations
            mel = batch(tried, tm, dev)[0]
            _, _, _, said, (lp, ec, dec, cp) = m(mel, None, sample=True)
            told = name_tensor(tried); got = said_name(said.detach().cpu(), tried); truth = (got == told).float()          # 1 where the letter was right (told is 0 where there is no letter: right if it said nothing)
            # the separate dopamine model is trained on what the teacher says about the tries (true/false for each letter), plus the teacher showing the right answer (told, told) and a few slips
            if a.arm in ("self", "mix"): D = None                                                              # no separate model and no truth: only the brain's own signals
            slip = told.clone(); pos = torch.randint(0, NP, (len(tried),)); slip[torch.arange(len(tried)), pos] = torch.randint(1, V, (len(tried),))
            X, Y, Z = torch.cat([told, told, got]), torch.cat([told, slip, told]), torch.cat([torch.ones_like(truth), (slip == told).float(), truth])
            if D is not None: dl = F.binary_cross_entropy_with_logits(D(X, Y), Z); dopt.zero_grad(); dl.backward(); dopt.step()
            with torch.no_grad():
                if a.arm == "dopa": r = torch.sigmoid(D(told, got))
                elif a.arm == "oracle": r = truth
                else: r = own_signals(said.detach(), lp.detach(), cp, tried, a.wa, a.wh)                                  # (B,NP): from the brain's own signals only
            if a.tries == 1: adv = r - base; base = 0.95 * base + 0.05 * r.mean(0)
            else:                                                                    # prediction error for THIS situation: the reward minus the mean of the other attempts at it
                g_ = r.view(-1, a.tries, NP); adv = (r - ((g_.sum(1, keepdim=True) - g_) / (a.tries - 1)).view(-1, NP))
            adv = torch.where(adv > 0, adv, a.lam * adv) * a.gain                              # losses may weigh more than gains (amygdala / dopamine dips)
            k = ec.cpu() - torch.tensor([c["off"] for c in tried])[:, None]                                   # which name letter this decision belongs to
            use = dec.cpu() & (k >= 0) & (k < NP) & (said.detach().cpu() > 0)                          # credit only the moment a letter was CHOSEN (the waiting moments between are noise)
            w = torch.zeros_like(lp); w[use] = adv.gather(1, k.clamp(0, NP - 1))[use]
            if a.nogo: pg = -(w.clamp(min=0).detach() * lp + w.clamp(max=0).detach() * m.lp_nogo.cpu()).sum() / len(tried)
            else: pg = -(w.detach() * lp).sum() / len(tried)
            loss = loss + pg; rr = r.mean().item()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        if it % 25 == 0: print(f"  [{a.phase}/{a.arm}] step {it:4d} speech-ce {ce.item():.3f} look {look.item():.3f} reward {rr:.3f} policy {pg.item():+.3f} [{(time.time() - t0) / 60:.1f} min]", flush=True)
        if it % max(1, steps // 3) == 0 or it == steps:
            w_, l_ = eval_names(m, test, tm, dev, 100 if it < steps else 200); print(f"  >> unseen names, free-running: whole name exact {w_:.2f} | name letters right {l_:.2f}", flush=True)
    if a.phase == "A": torch.save(m.state_dict(), "A.pt"); print("saved A.pt")
    else: print(f"RESULT {a.arm}: whole name exact {w_:.2f} | name letters right {l_:.2f}")


if __name__ == "__main__":
    main()
