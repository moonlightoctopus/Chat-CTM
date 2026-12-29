"""Hardware-style BACKWARD pass for training: what a separate, imperfect analog "backward chip" would do.

Forward stays exact. On the way back, every error signal that crosses a layer (the gradient wrt the layer's
input = the transposed matrix-vector product) and every weight-update (the gradient wrt the weights = the outer
product) gets
  * multiplicative noise  g * (1 + sigma * N(0,1))    (backward tile weights differ from the forward tile's,
                                                         read-out noise)
  * rounding to `bits` bits with a per-tensor scale     (the converters on the backward chip).
spec = "sigma,bits"   e.g. "0.1,6"   (bits 0 = no rounding).  mode "fa" (feedback alignment) = see apply().
Training only (the hooks act during backward, so inference is untouched).
"""
import torch, torch.nn as nn

def _hw(g, sigma, bits, sr=False):
    if g is None or not torch.is_tensor(g) or not g.is_floating_point() or g.numel() == 0: return g
    h = g
    if sigma > 0: h = h * (1 + sigma * torch.randn_like(h))
    if bits > 0:
        q = float(2 ** (bits - 1) - 1)
        s = h.detach().abs().amax().clamp_min(1e-30) / q
        z = h / s
        z = torch.floor(z + torch.rand_like(z)) if sr else torch.round(z)     # sr = stochastic rounding (unbiased on average)
        h = z.clamp_(-q, q) * s
    return h.to(g.dtype)

def apply(model, spec, weights_too=True):
    parts = spec.split(",")
    sigma, bits = float(parts[0]), float(parts[1]); sr = len(parts) > 2 and parts[2] == "sr"
    n = 0
    def hook(mod, gin, gout):
        return tuple(_hw(g, sigma, int(bits), sr) if torch.is_tensor(g) else g for g in gin)
    for mod in model.modules():
        if isinstance(mod, (nn.Linear, nn.GRU, nn.Conv1d, nn.Conv3d)):
            mod.register_full_backward_hook(hook); n += 1
    if weights_too:
        for p in model.parameters():
            if p.dim() >= 2 and p.requires_grad:
                p.register_hook(lambda g: _hw(g, sigma, int(bits), sr))
    print(f"bwd_hw: sigma={sigma} bits={int(bits)} sr={sr} on {n} modules (+ weight updates)", flush=True)
    return n
