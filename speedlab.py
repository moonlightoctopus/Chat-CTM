"""python stream.py speedlab : small GPU timing experiments (what is the speech-area GRU costing, can a CUDA graph remove its launch overhead?)"""
import time, torch, torch.nn as nn


def sync(): torch.cuda.synchronize()


def timeit(fn, n=5):
    fn(); fn(); sync(); t0 = time.time()
    for _ in range(n): fn()
    sync(); return (time.time() - t0) / n * 1000


def main():
    dev = "cuda"; B, T = 16, 640; torch.manual_seed(0)
    print("device", torch.cuda.get_device_name(0), "| torch", torch.__version__, flush=True)
    for bf in (False, True):
        for hid in (256,):
            gru = nn.GRU(160, hid, batch_first=True).to(dev); x = torch.randn(B, T, 160, device=dev, requires_grad=True)
            if bf: gru = gru.to(torch.bfloat16); x = torch.randn(B, T, 160, device=dev, dtype=torch.bfloat16, requires_grad=True)
            def eager():
                x.grad = None; gru.zero_grad(set_to_none=True); out, _ = gru(x); out.float().sum().backward()
            def fwd_only():
                with torch.no_grad(): gru(x)
            print(f"GRU {'bf16' if bf else 'fp32'} hidden {hid}: forward only {timeit(fwd_only):.1f} ms | forward+backward eager {timeit(eager):.1f} ms", flush=True)
            if bf: continue
            class W(nn.Module):
                def __init__(s): super().__init__(); s.g = gru
                def forward(s, z): return s.g(z)[0]
            try:
                w = W().to(dev); xs = torch.randn(B, T, 160, device=dev, requires_grad=True); gw = torch.cuda.make_graphed_callables(w, (xs,))
                x2 = torch.randn(B, T, 160, device=dev, requires_grad=True)
                def graphed():
                    x2.grad = None; w.zero_grad(set_to_none=True); out = gw(x2); out.float().sum().backward()
                print(f"   same inside a CUDA graph: {timeit(graphed):.1f} ms", flush=True)
            except Exception as e: print("   CUDA graph failed:", str(e)[:300], flush=True)
    # one tiny elementwise launch costs?
    a = torch.randn(1000, device=dev)
    print(f"1000 tiny launches: {timeit(lambda: [a.add_(1) for _ in range(1000)]):.1f} ms (launch overhead check)", flush=True)
