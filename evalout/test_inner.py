import sys, torch
sys.path.insert(0, ".")
import stream as S_
torch.manual_seed(0); torch.set_num_threads(6)
ck = torch.load("pilot/nU2.pt", map_location="cpu"); cfg = dict(ck["cfg"]); cfg["spont"] = 0.0
a = S_.build(cfg); a.load_state_dict(ck["model"]); a.eval(); a.spont = 0.0
b = S_.build(dict(cfg, pipe_inner=1)); miss, unexp = b.load_state_dict(ck["model"], strict=False); b.eval(); b.spont = 0.0
print("missing from the old checkpoint:", miss, "| unexpected:", unexp)
mel = torch.randn(2, 60, 40); fb = torch.randint(0, 257, (2, 60))
with torch.no_grad():
    sa, ha = a(mel, fb)[:2]; sb, hb = b(mel, fb)[:2]
    print("zero link vs old model: max diff", float((sa - sb).abs().max()), float((ha - hb).abs().max()))
    torch.nn.init.normal_(b.inner.weight, 0, 0.5)
    sb2 = b(mel, fb)[0]; print("random link changes the output by", float((sb2 - sa).abs().max()))
    x, h = b.zero_state(2, mel); out = []
    for t in range(60): x, h = b.step(x, h, mel[:, t], fb[:, t]); out.append(b.speak_logits(x))
    print("training path vs moment-by-moment path: max diff", float((torch.stack(out, 1) - sb2).abs().max()))
b.train(); loss = b(mel, fb)[0].square().mean(); loss.backward(); print("gradient reaches the link:", float(b.inner.weight.grad.abs().sum()) > 0)
def run_steps(m):
    x, h = m.zero_state(2, mel); out = []
    for t in range(60): x, h = m.step(x, h, mel[:, t], fb[:, t]); out.append(m.speak_logits(x))
    return torch.stack(out, 1)
with torch.no_grad():
    a.eval(); print("OLD model, training path vs step: max diff", float((run_steps(a) - a(mel, fb)[0]).abs().max()), "| hear_at", a.hear_at, "chunk", a.chunk)
    torch.nn.init.zeros_(b.inner.weight); b.eval(); print("zero link, step vs old step:", float((run_steps(b) - run_steps(a)).abs().max()))
