"""listen_mem: forward() and step() must agree, and the store must only contain the current turn."""
import sys, torch
sys.path.insert(0, ".")
from listen_mem import ListenMem, NONE

torch.manual_seed(0)
m = ListenMem(48, 32, d=16, heads=2, dh=8, post=12, ptr=int(sys.argv[1]) if len(sys.argv) > 1 else 0, look2="two" in sys.argv).eval()
if "two" in sys.argv: torch.nn.init.normal_(m.steer2.weight, std=0.5)
torch.nn.init.normal_(m.out.weight)
B, T = 3, 90
sil = torch.zeros(40)
mel = torch.zeros(B, T, 40) + 0.05 * torch.randn(B, T, 40)
fb = torch.full((B, T), NONE)
for b in range(B):                                    # sound, own speech, sound again, own speech
    mel[b, 3 + b:20] += 2; fb[b, 26:34] = 65; mel[b, 45:60 + b] += 2; fb[b, 70:80] = 66
heard, p, h1 = torch.randn(B, T, 48), torch.rand(B, T, 256), torch.randn(B, T, 32)
with torch.no_grad():
    full = m(mel, sil, fb, heard, p, h1)
    st = None; live = []
    for t in range(T):
        o, st = m.step(mel[:, t], sil, fb[:, t], heard[:, t], p[:, t], h1[:, t], st); live.append(o)
    live = torch.stack(live, 1)
print("forward vs step: max difference", float((full - live).abs().max()), "| output scale", float(full.abs().mean()))
# changing what was heard in the FIRST turn must not matter once the second turn has sound
h2 = heard.clone(); h2[:, :30] = torch.randn(B, 30, 48)
with torch.no_grad(): other = m(mel, sil, fb, h2, p, h1)
d = (other - full).abs().amax(-1)[0]
print("old turn changed -> difference while listening/answering turn 1:", float(d[3:44].max()), "| in turn 2 (post-GRU memory aside):", float(d[60:].max()))
