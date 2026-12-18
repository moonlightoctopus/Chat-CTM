"""The newness signal: no effect at the start, training path == live path once it acts (with and without the sentence cue), and it learns from zero."""
import sys, torch
sys.path.insert(0, ".")
import listen_mem as L
torch.set_num_threads(4)
H, h = 96, 64; B, T = 3, 200; sil = torch.zeros(40)
for mode, ep in ((1, 0), (4, 1), (4, 2)):
    torch.manual_seed(1)
    m = L.ListenMem(H, h, look2=True, recall=mode, episode=ep, recency=True).eval(); base = L.ListenMem(H, h, look2=True, recall=mode, episode=ep).eval()
    with torch.no_grad():
        for lin in (m.out, m.rc_out, m.steer2): lin.weight.normal_(0, 0.05)
        if m.wide: m.rw_out.weight.normal_(0, 0.05)
        if m.gated: m.rc_gate.weight.normal_(0, 0.5)
        if ep: m.rc_ep_q.weight.normal_(0, 1.0)
    base.load_state_dict({k: v for k, v in m.state_dict().items() if not k.startswith("rc_age")})
    mel = torch.randn(B, T, 40) * 0.05; fb = torch.full((B, T), L.NONE)
    for b in range(B):      # three sentences, then a question; replies between them
        mel[b, 5 + b:30] += 2.0; fb[b, 40:50] = 97; mel[b, 60:80 + b] += 2.0; mel[b, 82:88] += 2.0; fb[b, 95:105] = 98; mel[b, 110:135 - b] += 2.0; fb[b, 145:150] = 99; mel[b, 160:180] += 2.0
    heard, h1 = torch.randn(B, T, H), torch.randn(B, T, h); p = torch.randn(B, T, 256).softmax(-1)
    def live():
        st, out = None, []
        for t in range(T):
            y, st = m.step(mel[:, t], sil, fb[:, t], heard[:, t], p[:, t], h1[:, t], st); out.append(y)
        return torch.stack(out, 1)
    with torch.no_grad():
        start = (m(mel, sil, fb, heard, p, h1) - base(mel, sil, fb, heard, p, h1)).abs().max()
        m.rc_age.weight.normal_(0, 1.0); m.rc_age.bias.fill_(2.0)
        whole = m(mel, sil, fb, heard, p, h1)
        print(f"mode {mode} cue {ep}: difference at the start {start:.1e} | newness changes the output by {(whole - base(mel, sil, fb, heard, p, h1)).abs().max():.3f} | training vs live {(whole - live()).abs().max():.1e} (outputs ~{whole.abs().mean():.2f})")
    m.train(); m.rguide = (torch.tensor([0, 1]), torch.tensor([170, 175]), torch.tensor([12.0, 70.0]))
    with torch.no_grad(): m.rc_age.weight.zero_(); m.rc_age.bias.zero_()
    out = m(mel, sil, fb, heard, p, h1); (out.square().mean() + m.rguide_loss).backward()
    print(f"        gradient from zero reaches it: {m.rc_age.weight.grad.abs().sum() + m.rc_age.bias.grad.abs().sum():.4f}; look loss {m.rguide_loss.item():.3f}")
