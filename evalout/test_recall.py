"""The recall memory must compute the same thing in training (whole time line) and live (moment by moment), and must see ONLY earlier turns."""
import sys, torch
sys.path.insert(0, ".")
import listen_mem as L
torch.manual_seed(1); torch.set_num_threads(4)
H, h = 96, 64
m = L.ListenMem(H, h, look2=True, recall=True).eval()
with torch.no_grad():
    for lin in (m.out, m.rc_out, m.steer2): lin.weight.normal_(0, 0.05)
B, T = 3, 150; sil = torch.zeros(40)
mel = torch.randn(B, T, 40) * 0.05; fb = torch.full((B, T), L.NONE)
for b in range(B):
    mel[b, 5 + b:35] += 2.0; fb[b, 45:55] = 97           # turn 1, then it speaks
    mel[b, 65:90 + b] += 2.0; fb[b, 100:112] = 98        # turn 2, then it speaks
    mel[b, 120:140] += 2.0                               # turn 3
heard, h1 = torch.randn(B, T, H), torch.randn(B, T, h); p = torch.randn(B, T, 256).softmax(-1)
with torch.no_grad():
    whole = m(mel, sil, fb, heard, p, h1)
    st = None; steps = []
    for t in range(T):
        y, st = m.step(mel[:, t], sil, fb[:, t], heard[:, t], p[:, t], h1[:, t], st); steps.append(y)
    steps = torch.stack(steps, 1)
    print("training vs live, biggest difference: %.2e (outputs are about %.2f)" % ((whole - steps).abs().max(), whole.abs().mean()))
    # change what was said in turn 1: the turn-3 output must change through the recall memory, and not at all without it
    heard2 = heard.clone(); heard2[:, 5:35] = torch.randn_like(heard2[:, 5:35])
    other = m(mel, sil, fb, heard2, p, h1)
    print("turn-3 output changes when turn 1 changes, with recall: %.4f" % (whole[:, 122:150] - other[:, 122:150]).abs().max())
    m.recall = False
    a, b_ = m(mel, sil, fb, heard, p, h1), m(mel, sil, fb, heard2, p, h1)
    print("                                           without recall: %.4f" % (a[:, 122:150] - b_[:, 122:150]).abs().max())
