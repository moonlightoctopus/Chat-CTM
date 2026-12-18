"""the model with --listen: warm start gives the same output as before; forward() and step() still agree on the letters; gradients reach the new parts."""
import json, sys, torch
sys.path.insert(0, ".")
import stream as S_

torch.set_num_threads(4)
ck = torch.load("pilot/nU3.pt", map_location="cpu"); cfg = ck["cfg"]; st = ck["stats"]; S_.STRIDE = 2; S_.S = 2; S_.LATENCY = 12
sil = (st["floor"] - st["mean"]) / st["std"]
old = S_.build(cfg); old.load_state_dict(ck["model"]); old.eval(); old.silence.copy_(sil)
new = S_.build(dict(cfg, pipe_listen=1)); old.spont = new.spont = 0.0; miss, unexp = new.load_state_dict(ck["model"], strict=False); new.eval(); new.silence.copy_(sil)
print("new tensors:", len(miss), "unexpected:", len(unexp), "| new weights: %.2fM" % (sum(p.numel() for n, p in new.named_parameters() if n.startswith("listen.")) / 1e6))
its = S_.load_items_norm("data_und_say.pt", ["v0"], 2, st)
torch.manual_seed(0)
mel, fb, tg, wins = S_.make_stream(its[:6], sil[None], 3, S_._Seq(its[:3], 1), splice=False)
with torch.no_grad(): a = old(mel[None], fb[None])[0]; b = new(mel[None], fb[None])[0]
print("warm start difference (zero-initialised output):", float((a - b).abs().max()))
with torch.no_grad():
    torch.nn.init.normal_(new.listen.out.weight, std=0.1)
    full = new(mel[None], fb[None])[0][0]; x, h = new.zero_state(1, mel); live = []
    for t in range(len(mel)):
        x, h = new.step(x, h, mel[None, t], fb[None, t]); live.append(new.speak_logits(x)[0])
live = torch.stack(live)
x2, h2 = old.zero_state(1, mel); lo = []
with torch.no_grad():
    for t in range(len(mel)):
        x2, h2 = old.step(x2, h2, mel[None, t], fb[None, t]); lo.append(old.speak_logits(x2)[0])
    fo = old(mel[None], fb[None])[0][0]
print("same top letter, training path vs live path: with memory %.4f | without (before) %.4f" % (float((full.argmax(1) == live.argmax(1)).float().mean()), float((fo.argmax(1) == torch.stack(lo).argmax(1)).float().mean())))
print("max logit gap: with memory %.3f | without %.3f" % (float((full - live).abs().max()), float((fo - torch.stack(lo)).abs().max())))
new.train(); out = new(mel[None], fb[None])[0]; torch.nn.functional.cross_entropy(out[0], tg).backward()
for n in ("val_in", "wk", "wq", "out"): print("  grad", n, float(getattr(new.listen, n).weight.grad.norm()))
