"""nM3 + second look: identical at the start; training and live paths agree once the second look is active; the new parts get gradients."""
import sys, torch
sys.path.insert(0, ".")
import stream as S_
torch.set_num_threads(3); S_.STRIDE = 2; S_.S = 2; S_.LATENCY = 12
ck = torch.load("pilot/nM3.pt", map_location="cpu"); st = ck["stats"]; sil = (st["floor"] - st["mean"]) / st["std"]
old = S_.build(ck["cfg"]); old.load_state_dict(ck["model"]); new = S_.build(dict(ck["cfg"], pipe_listen=2)); miss, unexp = new.load_state_dict(ck["model"], strict=False)
for m in (old, new): m.eval(); m.spont = 0.0; m.silence.copy_(sil)
print("new tensors", len(miss), "unexpected", len(unexp))
its = S_.load_items_norm("data_und_who.pt", ["v0"], 2, st)
mel, fb, tg, wins = S_.make_stream(its[:3], sil[None], 3, S_._Seq(its[:3], 1), splice=False)
with torch.no_grad():
    a = old(mel[None], fb[None])[0]; b = new(mel[None], fb[None])[0]; print("warm start difference", float((a - b).abs().max()))
    torch.nn.init.normal_(new.listen.steer2.weight, std=0.05)
    full = new(mel[None], fb[None])[0][0]; x, h = new.zero_state(1, mel); live = []
    for t in range(len(mel)):
        x, h = new.step(x, h, mel[None, t], fb[None, t]); live.append(new.speak_logits(x)[0])
live = torch.stack(live)
print("second look active: same top letter, training vs live %.4f | changed vs one look: %.3f" % (float((full.argmax(1) == live.argmax(1)).float().mean()), float((full - a[0]).abs().max())))
new.train(); new.listen.guide = S_._look_rows([wins], len(tg)); out = new(mel[None], fb[None])[0]
(torch.nn.functional.cross_entropy(out[0], tg) + 0.3 * new.listen.guide_loss).backward()
print("grads: " + " ".join(f"{n} {float(getattr(new.listen, n).weight.grad.norm()):.4f}" for n in ("find_q", "find_k", "find_v", "steer", "steer2")))
