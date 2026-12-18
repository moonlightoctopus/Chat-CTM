"""The speech-area GRU as CUDA-graph replays.

Why: PyTorch's cuDNN GRU launches ~3000 tiny kernels per training step (one per moment and direction); on this laptop one launch costs ~12 us of CPU
(measured: 1000 tiny launches 12 ms), so the GPU sat idle for ~25 ms of every step waiting for them.  A CUDA graph records the whole sequence once and
replays it with ONE launch.  Same maths, same kernels: forward+backward 37.7 ms -> 11.9 ms in the lab test.
One graph per batch shape (batch lengths come in a few multiples of --pad_to); all graphs share one memory pool."""
import time
import torch, torch.nn as nn


class _Wrap(nn.Module):
    def __init__(self, gru): super().__init__(); self.gru = gru
    def forward(self, x): return self.gru(x)[0]


class GraphedGRU:
    def __init__(self, gru): self.gru, self.pool, self.cache = gru, None, {}

    def __call__(self, x):
        key = (tuple(x.shape), x.dtype)
        fn = self.cache.get(key)
        if fn is None:
            if self.pool is None: self.pool = torch.cuda.graph_pool_handle()
            sample = torch.zeros_like(x, requires_grad=True)
            _orig = torch.cuda.graph.__init__                                                 # the data thread keeps pinning memory: capture in thread-local mode so its CUDA calls cannot break the capture
            def _local(self_, cuda_graph, *a_, **kw_): kw_["capture_error_mode"] = "thread_local"; _orig(self_, cuda_graph, *a_, **kw_)
            torch.cuda.graph.__init__ = _local
            try: fn = torch.cuda.make_graphed_callables(_Wrap(self.gru), (sample,), pool=self.pool)
            finally: torch.cuda.graph.__init__ = _orig
            self.cache[key] = fn
        return fn(x)


def selftest():
    """python stream.py grugraph : graphed GRU against the ordinary one (outputs, input gradient, weight gradients) and timing"""
    torch.manual_seed(0); dev = "cuda"
    print("device", torch.cuda.get_device_name(0), "| torch", torch.__version__, flush=True)
    torch.backends.cudnn.allow_tf32 = True
    gru = nn.GRU(160, 256, batch_first=True).to(dev).train(); gg = GraphedGRU(gru)
    worst = 0.0
    for T in (576, 640, 608, 640, 576):
        x0 = torch.randn(16, T, 160, device=dev); w = torch.randn(16, T, 256, device=dev)
        res = []
        for graphed in (False, True):
            gru.zero_grad(set_to_none=True); x = x0.clone().requires_grad_(True)
            out = gg(x) if graphed else gru(x)[0]
            (out * w).sum().backward(); torch.cuda.synchronize()
            res.append((out.detach().clone(), x.grad.clone(), [p.grad.clone() for p in gru.parameters()]))
        d_out = float((res[0][0] - res[1][0]).abs().max()); d_x = float((res[0][1] - res[1][1]).abs().max() / res[0][1].abs().max())
        d_w = max(float((a - b).abs().max() / a.abs().max()) for a, b in zip(res[0][2], res[1][2]))
        print(f"T={T}: output diff {d_out:.1e} | input-gradient diff (relative) {d_x:.1e} | weight-gradient diff (relative, worst) {d_w:.1e} | graphs {len(gg.cache)}", flush=True); worst = max(worst, d_out, d_x, d_w)
    print("GRAPH CORRECT" if worst < 1e-3 else f"GRAPH MISMATCH (worst {worst:.1e})", flush=True)
    x0 = torch.randn(16, 640, 160, device=dev, requires_grad=True)
    for label, fn in (("eager", lambda: gru(x0)[0]), ("graphed", lambda: gg(x0))):
        def step():
            gru.zero_grad(set_to_none=True); x0.grad = None; fn().float().sum().backward()
        for _ in range(3): step()
        torch.cuda.synchronize(); t0 = time.time()
        for _ in range(10): step()
        torch.cuda.synchronize(); print(f"{label}: forward+backward {(time.time() - t0) / 10 * 1000:.1f} ms", flush=True)
    print(f"GPU memory allocated {torch.cuda.memory_allocated() / 1e6:.0f} MB, reserved {torch.cuda.memory_reserved() / 1e6:.0f} MB", flush=True)
