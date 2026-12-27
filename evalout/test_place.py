import torch, pipes
torch.manual_seed(0)
kw = dict(G=4, C=8, L=4, chunk=8, mouth='mean', n_mel=40)
base = pipes.StreamPipe(**kw).eval(); pl = pipes.StreamPipe(place=1, **kw).eval()
print(pl.load_state_dict(base.state_dict(), strict=False).missing_keys[:3])
mel = torch.randn(2, 29, 40); fb = torch.full((2, 29), 257)
with torch.no_grad():
    print("zero == baseline:", torch.allclose(base(mel, fb)[0], pl(mel, fb)[0], atol=1e-6))
    for n, p in pl.named_parameters():
        if "cell_valve" in n or "cell_gain" in n: p.normal_(0, 0.5)
    par = pl(mel, fb)[0]; print("changes output:", not torch.allclose(par, base(mel, fb)[0], atol=1e-4))
    st, _ = pl.zero_state(2, mel[:, 0]); o = []
    for t in range(29): st, _ = pl.step(st, None, mel[:, t], fb[:, t]); o.append(pl.speak_logits(st))
    print("parallel == live:", torch.allclose(par, torch.stack(o, 1), atol=1e-4))
pl.train(); pl(mel, fb)[0].square().mean().backward()
print("grads:", all(float(l.cell_valve.grad.abs().sum()) > 0 and float(l.cell_gain.grad.abs().sum()) > 0 for l in pl.layers))
