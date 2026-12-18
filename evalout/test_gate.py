import sys, torch
sys.path.insert(0, ".")
import listen_mem as L
torch.manual_seed(1); torch.set_num_threads(2)
H, h = 96, 64
m = L.ListenMem(H, h, look2=True, recall=2).eval()
plain = L.ListenMem(H, h, look2=True, recall=1).eval()
with torch.no_grad():
    for lin in (m.out, m.rc_out, m.steer2): lin.weight.normal_(0, 0.05)
    m.rc_gate.weight.normal_(0, 0.5); m.rc_gate.bias.fill_(0.0)
B, T = 3, 150; sil = torch.zeros(40)
mel = torch.randn(B, T, 40) * 0.05; fb = torch.full((B, T), L.NONE)
for b in range(B):
    mel[b, 5 + b:35] += 2.0; fb[b, 45:55] = 97; mel[b, 65:90 + b] += 2.0; fb[b, 100:112] = 98; mel[b, 120:140] += 2.0
heard, h1 = torch.randn(B, T, H), torch.randn(B, T, h); p = torch.randn(B, T, 256).softmax(-1)
with torch.no_grad():
    whole = m(mel, sil, fb, heard, p, h1); st = None; steps = []
    for t in range(T):
        y, st = m.step(mel[:, t], sil, fb[:, t], heard[:, t], p[:, t], h1[:, t], st); steps.append(y)
    print("training vs live with gate: %.2e" % (whole - torch.stack(steps, 1)).abs().max())
    heard2 = heard.clone(); heard2[:, 5:35] = torch.randn_like(heard2[:, 5:35])
    other = m(mel, sil, fb, heard2, p, h1)
    print("turn-3 output depends on turn 1 through an open-ish gate: %.4f" % (whole[:, 122:150] - other[:, 122:150]).abs().max())
    m.rc_gate.bias.fill_(-40.0); m.rc_gate.weight.zero_()
    a, b_ = m(mel, sil, fb, heard, p, h1), m(mel, sil, fb, heard2, p, h1)
    print("                                    through a shut gate:  %.4f" % (a[:, 122:150] - b_[:, 122:150]).abs().max())
    plain.load_state_dict({k: v for k, v in m.state_dict().items() if not k.startswith("rc_gate")}); m.rc_gate.bias.fill_(4.0)
    print("newly added gate (open) vs ungated model, biggest difference: %.4f (outputs ~%.2f)" % ((m(mel, sil, fb, heard, p, h1) - plain(mel, sil, fb, heard, p, h1)).abs().max(), plain(mel, sil, fb, heard, p, h1).abs().mean()))
