import torch, pipes
torch.manual_seed(0)
kw = dict(G=4, C=8, L=4, chunk=8, mouth='mean', n_mel=40)
base = pipes.StreamPipe(**kw).eval()
td = pipes.StreamPipe(topdown=16, **kw).eval()
print(td.load_state_dict(base.state_dict(), strict=False))
mel = torch.randn(2, 29, 40); fb = torch.full((2, 29), 257)
with torch.no_grad():
    a = base(mel, fb)[0]; b = td(mel, fb)[0]
    print("zero-weight identical to baseline:", torch.allclose(a, b, atol=1e-6))
    for n, p in td.named_parameters():
        if n.startswith("td_out"): p.normal_(0, 0.5)
    par = td(mel, fb)[0]
    print("feedback changes output after chunk 1 only: first chunk same", torch.allclose(par[:, :8], a[:, :8], atol=1e-6), "later differs", not torch.allclose(par[:, 8:], a[:, 8:], atol=1e-4))
    st, _ = td.zero_state(2, mel[:, 0]); outs = []
    for t in range(29):
        st, _ = td.step(st, None, mel[:, t], fb[:, t]); outs.append(td.speak_logits(st))
    live = torch.stack(outs, 1)
    print("parallel == live step by step:", torch.allclose(par, live, atol=1e-4), float((par - live).abs().max()))
# training: gradient reaches td weights, with and without checkpoint
td.train(); td.ckpt = True
loss = td(mel, fb)[0].square().mean(); loss.backward()
print("grad td_in", float(td.td_in.weight.grad.abs().sum()) > 0, "grad td_out", float(td.td_out.weight.grad.abs().sum()) > 0)
