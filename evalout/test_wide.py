import sys, torch
sys.path.insert(0, ".")
import listen_mem as L
torch.set_num_threads(2)
H, h = 96, 64; B, T = 3, 150; sil = torch.zeros(40)
for mode in (3, 4):
    torch.manual_seed(1)
    m = L.ListenMem(H, h, look2=True, recall=mode).eval(); base = L.ListenMem(H, h, look2=True, recall=mode - 2).eval()
    with torch.no_grad():
        for lin in (m.out, m.rc_out, m.steer2): lin.weight.normal_(0, 0.05)
        if m.gated: m.rc_gate.weight.normal_(0, 0.5)
    base.load_state_dict({k: v for k, v in m.state_dict().items() if not k.startswith("rw_")})
    mel = torch.randn(B, T, 40) * 0.05; fb = torch.full((B, T), L.NONE)
    for b in range(B):
        mel[b, 5 + b:35] += 2.0; fb[b, 45:55] = 97; mel[b, 65:90 + b] += 2.0; fb[b, 100:112] = 98; mel[b, 120:140] += 2.0
    heard, h1 = torch.randn(B, T, H), torch.randn(B, T, h); p = torch.randn(B, T, 256).softmax(-1)
    with torch.no_grad():
        print(f"mode {mode}: new and unused, difference from the model without it: {(m(mel, sil, fb, heard, p, h1) - base(mel, sil, fb, heard, p, h1)).abs().max():.1e}")
        m.rw_out.weight.normal_(0, 0.05)
        whole = m(mel, sil, fb, heard, p, h1); st = None; steps = []
        for t in range(T):
            y, st = m.step(mel[:, t], sil, fb[:, t], heard[:, t], p[:, t], h1[:, t], st); steps.append(y)
        print(f"        training vs live: {(whole - torch.stack(steps, 1)).abs().max():.1e}  (outputs ~{whole.abs().mean():.2f})")
        heard2 = heard.clone(); heard2[:, 5:35] = torch.randn_like(heard2[:, 5:35])
        m.rc_out.weight.zero_(); m.rc_out.bias.zero_()
        print(f"        turn-3 output depends on turn 1 through the wide reader alone: {(m(mel, sil, fb, heard, p, h1) - m(mel, sil, fb, heard2, p, h1))[:, 122:150].abs().max():.4f}")
    m.train(); m.rguide = (torch.tensor([0, 1]), torch.tensor([125, 128]), torch.tensor([12.0, 20.0]))
    out = m(mel, sil, fb, heard, p, h1); (out.square().mean() + m.rguide_loss).backward()
    print(f"        gradients reach the new query {m.rw_q.weight.grad.abs().sum():.3f} and output {m.rw_out.weight.grad.abs().sum():.3f}; look loss {m.rguide_loss.item():.3f}")
