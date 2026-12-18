"""The 'physical' version of the stream CA: ONE persistent GPU kernel per stream.

Each stream gets one GPU block (one streaming multiprocessor); the whole 12x12x12 x 12-channel grid of that stream stays ON that chip for all T moments
(state in registers, tanh(state) in shared memory), exactly like a physical array that never moves its state through main memory and never gets re-launched.
  forward kernel : x_t = x_(t-1) + alpha * (bias + gain * conv5x5x5(tanh x_(t-1)) [+ ear on face z=0] - x_(t-1)) [+ spontaneous kicks], writes every x_t and the two output faces
  backward kernel: the ADJOINT recursion in reverse time (one transposed conv per moment); everything else (weight / gain / bias / alpha gradients) is then done as a few
                   huge batched convolutions by PyTorch, because it no longer has any sequential dependence.
Same maths as StreamCA(fast=False) - verified by `python stream.py catest` (GPU) and by the pure-torch twin below (CPU).   Only for G=12, C=12, k=5, not separable.

Loading: the kernels are compiled at run time with NVRTC (ships with PyTorch's CUDA build; no host compiler needed) and launched through the CUDA driver API (ctypes)."""
import ctypes, glob, math, os, sys, time
import torch, torch.nn.functional as F

C, G, N, K = 12, 12, 1728, 5
NT = 576                                                    # threads per block: 3 cells per thread

CUDA_SRC = r'''
#define C 12
#define G 12
#define N 1728
#define NT __NT__
#define CPT __CPT__
__device__ __forceinline__ unsigned int hash32(unsigned int x){ x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16; return x; }

// v3: the state x_t never lives in registers across the convolution - it is reloaded from xs (just written, still in cache), so only the accumulators need registers.
extern "C" __global__ void __launch_bounds__(NT, 1)
ca_forward(const float* __restrict__ inp, const float* __restrict__ w, const float* __restrict__ gain, const float* __restrict__ bias,
           const float* __restrict__ alpha, float* __restrict__ xs, float* __restrict__ cv, float* __restrict__ om, float* __restrict__ oh, int T, float spont, unsigned int seed)
{
    extern __shared__ float r_s[];                           // [ci][cell]  tanh(x) of the whole grid
    const int b = blockIdx.x, tid = threadIdx.x;
    int zc[CPT], yc[CPT], xc[CPT];
    #pragma unroll
    for (int k = 0; k < CPT; k++) { const int cell = tid + k * NT; zc[k] = cell / 144; yc[k] = (cell / 12) % 12; xc[k] = cell % 12; }
    for (int t = 0; t < T; t++) {
        const size_t base = (size_t)b * T + t;
        #pragma unroll
        for (int k = 0; k < CPT; k++) {
            const int cell = tid + k * NT;
            #pragma unroll
            for (int c = 0; c < C; c++) r_s[c * N + cell] = (t > 0) ? tanhf(xs[((base - 1) * C + c) * N + cell]) : 0.f;
        }
        __syncthreads();
        float acc[CPT][C];
        #pragma unroll
        for (int k = 0; k < CPT; k++) {
            #pragma unroll
            for (int c = 0; c < C; c++) acc[k][c] = 0.f;
        }
        for (int dz = -2; dz <= 2; dz++) for (int dy = -2; dy <= 2; dy++) for (int dx = -2; dx <= 2; dx++) {
            int nb[CPT]; bool ok[CPT]; bool any = false;
            #pragma unroll
            for (int k = 0; k < CPT; k++) {
                const int zz = zc[k] + dz, yy = yc[k] + dy, xx = xc[k] + dx;
                ok[k] = ((unsigned)zz < (unsigned)G) && ((unsigned)yy < (unsigned)G) && ((unsigned)xx < (unsigned)G);
                nb[k] = ok[k] ? (zz * 144 + yy * 12 + xx) : 0; any = any || ok[k];
            }
            if (!any) continue;
            const int tap = ((dz + 2) * 5 + (dy + 2)) * 5 + (dx + 2);
            #pragma unroll
            for (int ci = 0; ci < C; ci++) {
                const float4* wp = (const float4*)(w + (ci * 125 + tap) * 12);
                const float4 w0 = __ldg(wp), w1 = __ldg(wp + 1), w2 = __ldg(wp + 2);
                #pragma unroll
                for (int k = 0; k < CPT; k++) {
                    const float rv = ok[k] ? r_s[ci * N + nb[k]] : 0.f;
                    acc[k][0] += w0.x * rv; acc[k][1] += w0.y * rv; acc[k][2] += w0.z * rv; acc[k][3] += w0.w * rv;
                    acc[k][4] += w1.x * rv; acc[k][5] += w1.y * rv; acc[k][6] += w1.z * rv; acc[k][7] += w1.w * rv;
                    acc[k][8] += w2.x * rv; acc[k][9] += w2.y * rv; acc[k][10] += w2.z * rv; acc[k][11] += w2.w * rv;
                }
            }
        }
        #pragma unroll
        for (int k = 0; k < CPT; k++) {
            const int cell = tid + k * NT, z = zc[k], y = yc[k], xcc = xc[k];
            #pragma unroll
            for (int c = 0; c < C; c++) {
                const float xp = (t > 0) ? xs[((base - 1) * C + c) * N + cell] : 0.f;
                float drive = bias[c * N + cell] + acc[k][c] * gain[c * N + cell];
                if (z == 0) drive += inp[(base * C + c) * 144 + y * 12 + xcc];
                float xn = xp + (drive - xp) * alpha[c];
                if (spont > 0.f) {                           // spontaneous firing: 1% of the signals get a random kick of size spont
                    const unsigned int h = hash32(seed ^ hash32((unsigned int)((base * C + c) * 1728u) + (unsigned int)cell));
                    const float u = (h >> 8) * (1.0f / 16777216.0f);
                    if (u < 0.01f) {
                        const unsigned int h2 = hash32(h + 0x9e3779b9U), h3 = hash32(h2 + 0x85ebca6bU);
                        const float u1 = ((h2 >> 8) + 1) * (1.0f / 16777217.0f), u2 = (h3 >> 8) * (1.0f / 16777216.0f);
                        xn += spont * sqrtf(-2.f * logf(u1)) * cosf(6.2831853f * u2);
                    }
                }
                xs[(base * C + c) * N + cell] = xn;
                cv[(base * C + c) * N + cell] = acc[k][c];
                if (z == G - 1) om[base * 1728 + c * 144 + y * 12 + xcc] = tanhf(xn);
                if (y == 0)     oh[base * 1728 + c * 144 + z * 12 + xcc] = tanhf(xn);
            }
        }
        __syncthreads();                                     // everybody has finished reading r_s before it is rewritten
    }
}

// Gs must be zero on entry: Gs[t] holds the adjoint carried in from t+1, the kernel adds the output-face gradients and writes the adjoint of x_t back in place.
extern "C" __global__ void __launch_bounds__(NT, 1)
ca_backward(const float* __restrict__ wT, const float* __restrict__ gain, const float* __restrict__ alpha, const float* __restrict__ xs,
            const float* __restrict__ gm, const float* __restrict__ gh, float* Gs, int T)
{
    extern __shared__ float v_s[];                           // [co][cell]  alpha * gain * g  (the adjoint of the drive)
    const int b = blockIdx.x, tid = threadIdx.x;
    int zc[CPT], yc[CPT], xc[CPT];
    #pragma unroll
    for (int k = 0; k < CPT; k++) { const int cell = tid + k * NT; zc[k] = cell / 144; yc[k] = (cell / 12) % 12; xc[k] = cell % 12; }
    for (int t = T - 1; t >= 0; t--) {
        const size_t base = (size_t)b * T + t;
        #pragma unroll
        for (int k = 0; k < CPT; k++) {
            const int cell = tid + k * NT, z = zc[k], y = yc[k], xcc = xc[k];
            #pragma unroll
            for (int c = 0; c < C; c++) {
                float gg = Gs[(base * C + c) * N + cell];
                const float th = tanhf(xs[(base * C + c) * N + cell]);
                if (z == G - 1) gg += (1.f - th * th) * gm[base * 1728 + c * 144 + y * 12 + xcc];
                if (y == 0)     gg += (1.f - th * th) * gh[base * 1728 + c * 144 + z * 12 + xcc];
                Gs[(base * C + c) * N + cell] = gg;
                v_s[c * N + cell] = alpha[c] * gain[c * N + cell] * gg;
            }
        }
        if (t == 0) break;
        __syncthreads();
        const size_t pb = (size_t)b * T + (t - 1);
        float acc[CPT][C];
        #pragma unroll
        for (int k = 0; k < CPT; k++) {
            #pragma unroll
            for (int c = 0; c < C; c++) acc[k][c] = 0.f;
        }
        for (int dz = -2; dz <= 2; dz++) for (int dy = -2; dy <= 2; dy++) for (int dx = -2; dx <= 2; dx++) {
            int nb[CPT]; bool ok[CPT]; bool any = false;
            #pragma unroll
            for (int k = 0; k < CPT; k++) {
                const int zz = zc[k] - dz, yy = yc[k] - dy, xx = xc[k] - dx;
                ok[k] = ((unsigned)zz < (unsigned)G) && ((unsigned)yy < (unsigned)G) && ((unsigned)xx < (unsigned)G);
                nb[k] = ok[k] ? (zz * 144 + yy * 12 + xx) : 0; any = any || ok[k];
            }
            if (!any) continue;
            const int tap = ((dz + 2) * 5 + (dy + 2)) * 5 + (dx + 2);
            #pragma unroll
            for (int co = 0; co < C; co++) {
                const float4* wp = (const float4*)(wT + (co * 125 + tap) * 12);
                const float4 w0 = __ldg(wp), w1 = __ldg(wp + 1), w2 = __ldg(wp + 2);
                #pragma unroll
                for (int k = 0; k < CPT; k++) {
                    const float vv = ok[k] ? v_s[co * N + nb[k]] : 0.f;
                    acc[k][0] += w0.x * vv; acc[k][1] += w0.y * vv; acc[k][2] += w0.z * vv; acc[k][3] += w0.w * vv;
                    acc[k][4] += w1.x * vv; acc[k][5] += w1.y * vv; acc[k][6] += w1.z * vv; acc[k][7] += w1.w * vv;
                    acc[k][8] += w2.x * vv; acc[k][9] += w2.y * vv; acc[k][10] += w2.z * vv; acc[k][11] += w2.w * vv;
                }
            }
        }
        #pragma unroll
        for (int k = 0; k < CPT; k++) {
            const int cell = tid + k * NT;
            #pragma unroll
            for (int c = 0; c < C; c++) {
                const float th = tanhf(xs[(pb * C + c) * N + cell]);
                const float gt = Gs[(base * C + c) * N + cell];
                Gs[(pb * C + c) * N + cell] = (1.f - alpha[c]) * gt + (1.f - th * th) * acc[k][c];
            }
        }
        __syncthreads();
    }
}
'''
def make_src(cpt=4, nt=432): return CUDA_SRC.replace("__NT__", str(nt)).replace("__CPT__", str(cpt))
VARIANTS = [(4, 432), (6, 288), (8, 216), (3, 576)]            # (cells per thread, threads per block): cells per thread * threads = 1728
VARIANT = [(6, 288)]


# ----------------------------------------------------------------------------------------------------------------- pure-torch twin (CPU-testable, same layouts)


def fwd_torch(inp, wk, gain, bias, alpha):
    """twin of ca_forward (no spontaneous noise).  inp (B,T,C,G,G); wk (C,C,5,5,5); gain/bias (1,C,G,G,G); alpha (C,).  -> xs (B,T,C,N), om (B,T,1728), oh (B,T,1728)"""
    B, T = inp.shape[:2]; x = inp.new_zeros(B, C, G, G, G); xs, cvs, om, oh = [], [], [], []; a = alpha.view(1, C, 1, 1, 1)
    for t in range(T):
        conv = F.conv3d(torch.tanh(x), wk, padding=2)
        drive = torch.addcmul(bias, conv, gain); drive[:, :, 0] += inp[:, t]
        x = x + (drive - x) * a
        xs.append(x.reshape(B, C, N)); cvs.append(conv.reshape(B, C, N)); om.append(torch.tanh(x[:, :, -1]).flatten(1)); oh.append(torch.tanh(x[:, :, :, 0]).flatten(1))
    return torch.stack(xs, 1), torch.stack(cvs, 1), torch.stack(om, 1), torch.stack(oh, 1)


def adj_torch(wk, gain, alpha, xs, gm, gh):
    """twin of ca_backward: the adjoint recursion in reverse time -> Gs (B,T,C,N)"""
    B, T = xs.shape[:2]; g = xs.new_zeros(B, C, N); Gs = [None] * T; a = alpha.view(1, C, 1); gn = gain.reshape(1, C, N)
    for t in range(T - 1, -1, -1):
        th = torch.tanh(xs[:, t]).view(B, C, G, G, G); g = g.clone(); gv = g.view(B, C, G, G, G)
        gv[:, :, -1] += (1 - th[:, :, -1] ** 2) * gm[:, t].view(B, C, G, G)
        gv[:, :, :, 0] += (1 - th[:, :, :, 0] ** 2) * gh[:, t].view(B, C, G, G)
        Gs[t] = g
        if t == 0: break
        v = (a * gn * g).view(B, C, G, G, G)
        gr = F.conv_transpose3d(v, wk, padding=2).reshape(B, C, N)
        thp = torch.tanh(xs[:, t - 1])
        g = (1 - a) * g + (1 - thp ** 2) * gr
    return torch.stack(Gs, 1)


# ----------------------------------------------------------------------------------------------------------------- NVRTC + driver API loader
_MOD = {}


def _find_dll(patterns):
    dirs = [os.path.join(os.path.dirname(torch.__file__), "lib")] + [p for p in os.environ.get("PATH", "").split(os.pathsep) if p]
    cuda = os.environ.get("CUDA_PATH")
    if cuda: dirs += [os.path.join(cuda, "bin"), os.path.join(cuda, "bin", "x64")]
    for d in dirs:
        for pat in patterns:
            hits = sorted(glob.glob(os.path.join(d, pat)))
            if hits: return hits[-1]
    raise FileNotFoundError(f"no {patterns} found")


def compile_cubin(arch="sm_89", src=CUDA_SRC):
    """compile the kernels with NVRTC -> CUBIN bytes (needs no GPU)"""
    nv = ctypes.CDLL(_find_dll(["nvrtc64_*_0.dll", "nvrtc64_*.dll", "libnvrtc.so*"]))
    prog = ctypes.c_void_p(); r = nv.nvrtcCreateProgram(ctypes.byref(prog), src.encode(), b"ca_persistent.cu", 0, None, None)
    if r: raise RuntimeError(f"nvrtcCreateProgram {r}")
    opts = [f"--gpu-architecture={arch}".encode(), b"--std=c++14", b"-default-device"]; arr = (ctypes.c_char_p * len(opts))(*opts)
    r = nv.nvrtcCompileProgram(prog, len(opts), arr)
    n = ctypes.c_size_t(); nv.nvrtcGetProgramLogSize(prog, ctypes.byref(n)); log = ctypes.create_string_buffer(n.value); nv.nvrtcGetProgramLog(prog, log)
    if r: raise RuntimeError("NVRTC compile failed:\n" + log.value.decode(errors="replace"))
    nv.nvrtcGetCUBINSize(prog, ctypes.byref(n)); cub = ctypes.create_string_buffer(n.value); nv.nvrtcGetCUBIN(prog, cub)
    return cub.raw, log.value.decode(errors="replace")


def _load(variant=None):
    variant = variant or VARIANT[0]
    if ("fwd", variant) in _MOD: return
    torch.cuda.init(); torch.zeros(1, device="cuda")                      # make sure the primary context exists and is current
    maj, mnr = torch.cuda.get_device_capability(); cub, log = compile_cubin(f"sm_{maj}{mnr}", make_src(*variant))
    cu = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")
    mod = ctypes.c_void_p(); r = cu.cuModuleLoadData(ctypes.byref(mod), cub)
    if r: raise RuntimeError(f"cuModuleLoadData failed: {r}")
    fns = {}
    for name in ("ca_forward", "ca_backward"):
        f = ctypes.c_void_p(); r = cu.cuModuleGetFunction(ctypes.byref(f), mod, name.encode())
        if r: raise RuntimeError(f"cuModuleGetFunction {name}: {r}")
        r = cu.cuFuncSetAttribute(f, 8, ctypes.c_int(N * C * 4));
        if r: raise RuntimeError(f"cuFuncSetAttribute(max dynamic shared) {r}")
        fns[name] = f
    _MOD.update({("fwd", variant): fns["ca_forward"], ("bwd", variant): fns["ca_backward"], "cu": cu, "log": log}); _MOD.setdefault("mods", []).append(mod)


def _launch(fn, grid, args, nt):
    cu = _MOD["cu"]; holders = []
    for a in args:
        holders.append(ctypes.c_void_p(a.data_ptr()) if torch.is_tensor(a) else ctypes.c_int(a) if isinstance(a, int) and not isinstance(a, bool) else ctypes.c_float(a) if isinstance(a, float) else a)
    ptrs = (ctypes.c_void_p * len(holders))(*[ctypes.cast(ctypes.byref(h), ctypes.c_void_p) for h in holders])
    r = cu.cuLaunchKernel(fn, grid, 1, 1, nt, 1, 1, N * C * 4, ctypes.c_void_p(torch.cuda.current_stream().cuda_stream), ptrs, None)
    if r: raise RuntimeError(f"cuLaunchKernel failed: {r}")


def fwd_cuda(inp, wk, gain, bias, alpha, spont=0.0, seed=0):
    var = VARIANT[0]; _load(var); B, T = inp.shape[:2]
    w = wk.permute(1, 2, 3, 4, 0).contiguous(); xs = torch.empty(B, T, C, N, device=inp.device); cv = torch.empty_like(xs); om = torch.empty(B, T, 1728, device=inp.device); oh = torch.empty_like(om)
    _launch(_MOD[("fwd", var)], B, [inp.contiguous(), w, gain.reshape(-1).contiguous(), bias.reshape(-1).contiguous(), alpha.contiguous(), xs, cv, om, oh, int(T), float(spont), ctypes.c_uint(seed & 0xFFFFFFFF)], var[1])
    return xs, cv, om, oh


def adj_cuda(wk, gain, alpha, xs, gm, gh):
    var = VARIANT[0]; _load(var); B, T = xs.shape[:2]
    wT = wk.permute(0, 2, 3, 4, 1).contiguous(); Gs = torch.zeros_like(xs)
    _launch(_MOD[("bwd", var)], B, [wT, gain.reshape(-1).contiguous(), alpha.contiguous(), xs, gm.contiguous(), gh.contiguous(), Gs, int(T)], var[1])
    return Gs


# ----------------------------------------------------------------------------------------------------------------- autograd function
def bulk_grads(Gs, xs, cv, inp, wk, gain, bias, alpha, tb=48, tim=None):
    """parameter gradients from the adjoints, as big batched convolutions (no sequential dependence any more)"""
    B, T = xs.shape[:2]
    dbias = torch.zeros(C, N, device=xs.device); dgain = torch.zeros(C, N, device=xs.device); dalpha = torch.zeros(C, device=xs.device); dW = torch.zeros_like(wk)
    dinp = torch.empty_like(inp); gn = gain.reshape(1, 1, C, N); bs = bias.reshape(1, 1, C, N); a4 = alpha.view(1, 1, C, 1)
    for t0 in range(0, T, tb):
        t1 = min(T, t0 + tb); n = t1 - t0; g = Gs[:, t0:t1]; d = g * a4
        if tim is not None: torch.cuda.synchronize(); _t = time.time()
        xp = torch.cat([xs[:, t0 - 1:t0] if t0 > 0 else torch.zeros_like(xs[:, :1]), xs[:, t0:t1 - 1]], 1)           # x_(t-1) for t in the chunk
        rp = torch.tanh(xp).reshape(B * n, C, G, G, G)
        conv = cv[:, t0:t1]                                                                                          # saved by the forward kernel: no recompute
        dbias += d.sum((0, 1)); dgain += (d * conv).sum((0, 1)); dinp[:, t0:t1] = d.view(B, n, C, G, G, G)[:, :, :, 0]
        drive = bs + gn * conv; drive.view(B, n, C, G, G, G)[:, :, :, 0] += inp[:, t0:t1]
        dalpha += (g * (drive - xp)).sum((0, 1, 3))
        if tim is not None: torch.cuda.synchronize(); tim['elementwise'] = tim.get('elementwise', 0) + time.time() - _t; _t = time.time()
        dW += torch.nn.grad.conv3d_weight(rp, wk.shape, (d * gn).reshape(B * n, C, G, G, G), padding=2)
        if tim is not None: torch.cuda.synchronize(); tim['wgrad_conv'] = tim.get('wgrad_conv', 0) + time.time() - _t
    return dinp, dW, dgain.view_as(gain), dbias.view_as(bias), dalpha


class CAPersist(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inp, wk, gain, bias, alpha, spont, backend):
        inp, wk, gain, bias, alpha = [t.detach().float().contiguous() for t in (inp, wk, gain, bias, alpha)]
        if backend == "cuda": xs, cv, om, oh = fwd_cuda(inp, wk, gain, bias, alpha, spont, int(torch.randint(0, 2 ** 31 - 1, (1,)).item()))
        else: xs, cv, om, oh = fwd_torch(inp, wk, gain, bias, alpha)
        ctx.save_for_backward(xs, cv, inp, wk, gain, bias, alpha); ctx.backend = backend
        return om, oh

    @staticmethod
    def backward(ctx, gm, gh):
        xs, cv, inp, wk, gain, bias, alpha = ctx.saved_tensors; B, T = xs.shape[:2]
        gm, gh = gm.contiguous().float(), gh.contiguous().float()
        Gs = adj_cuda(wk, gain, alpha, xs, gm, gh) if ctx.backend == "cuda" else adj_torch(wk, gain, alpha, xs, gm, gh)
        dinp, dW, dgain, dbias, dalpha = bulk_grads(Gs, xs, cv, inp, wk, gain, bias, alpha)
        return dinp, dW, dgain, dbias, dalpha, None, None


def ca_persistent_run(inp, wk, gain, bias, alpha, spont=0.0, backend="cuda"):
    """inp (B,T,C,G,G) ear inputs for the z=0 face; returns the mouth-face and hear-face features (B,T,1728) each, with autograd"""
    with torch.autocast(device_type="cuda" if inp.is_cuda else "cpu", enabled=False):
        return CAPersist.apply(inp, wk, gain, bias, alpha, float(spont), backend)


def selftest():
    """GPU check (python stream.py catest): compiles, reports registers / spills, compares with the reference model, times both."""
    import time, traceback, stream
    try:
        assert torch.cuda.is_available(), "no CUDA device"
        dev = "cuda"; print("device", torch.cuda.get_device_name(0), torch.cuda.get_device_capability(), "| SMs", torch.cuda.get_device_properties(0).multi_processor_count, flush=True)
        v = ctypes.c_int()
        for var in VARIANTS:
            _load(var)
            print(f"variant (cells/thread, threads) = {var}:", " | ".join(f"{nm}: {_MOD[(nm, var)] and ''}" + ", ".join(f"{lab} {(_MOD['cu'].cuFuncGetAttribute(ctypes.byref(v), attr, _MOD[(nm, var)]), v.value)[1]}" for attr, lab in ((4, "regs"), (3, "spill B"))) for nm in ("fwd", "bwd")), flush=True)
        torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
        torch.manual_seed(0)

        def mk(persist, fast):
            return stream.StreamCA(G=12, C=12, spont=0.0, k=5, sep=False, fast=fast, persist=persist).to(dev)
        ref = mk(False, False); per = mk(True, True)
        with torch.no_grad():
            ref.bond.weight.mul_(3.0); ref.gain.add_(0.3 * torch.randn_like(ref.gain)); ref.bias.add_(0.2 * torch.randn_like(ref.bias)); ref.ear.weight.mul_(2.0); ref.raw_tau.add_(0.3 * torch.randn_like(ref.raw_tau))
        per.load_state_dict(ref.state_dict())
        for T in (24, 200):
            B = 2; mel = torch.randn(B, T, 40, device=dev); fb = torch.randint(0, 258, (B, T), device=dev); tgt = torch.randint(0, 257, (B, T), device=dev)
            def loss(m):
                lm, lh = m(mel, fb); return torch.nn.functional.cross_entropy(lm.reshape(-1, 257), tgt.reshape(-1)) + 0.5 * torch.nn.functional.cross_entropy(lh.reshape(-1, 257), tgt.reshape(-1))
            ref.zero_grad(); per.zero_grad(); ref.train(); per.train(); l1 = loss(ref); l1.backward(); l2 = loss(per); l2.backward()
            print(f"T={T}: loss reference {l1.item():.6f} persistent {l2.item():.6f} (diff {abs(l1.item() - l2.item()):.1e})", flush=True)
            pr, pp = dict(ref.named_parameters()), dict(per.named_parameters())
            print("   grad relative differences:", {n: f"{float((pr[n].grad - pp[n].grad).abs().max() / pr[n].grad.abs().max().clamp(min=1e-12)):.1e}" for n in ("bond.weight", "gain", "bias", "raw_tau", "ear.weight", "mouth.weight")}, flush=True)
        # speed: batch 16, 600 moments (stride 2), training step = forward + backward
        B, T = 16, 600; mel = torch.randn(B, T, 40, device=dev); fb = torch.randint(0, 258, (B, T), device=dev); tgt = torch.randint(0, 257, (B, T), device=dev)
        def timed(m, label, n=3):
            m.train()
            for i in range(n + 1):
                if i == 1: torch.cuda.synchronize(); t0 = time.time(); torch.cuda.reset_peak_memory_stats()
                m.zero_grad(); lm, lh = m(mel, fb); (torch.nn.functional.cross_entropy(lm.reshape(-1, 257), tgt.reshape(-1)) + torch.nn.functional.cross_entropy(lh.reshape(-1, 257), tgt.reshape(-1))).backward()
            torch.cuda.synchronize(); dt = (time.time() - t0) / n; print(f"  {label}: {dt:.3f} s per training step (batch {B}, {T} moments), peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True); return dt
        torch.backends.cudnn.allow_tf32 = True; torch.backends.cudnn.benchmark = True
        refslow = mk(False, False); refslow.ckpt = True; fastm = mk(False, True); fastm.ckpt = True; pm = mk(True, True)
        a = timed(refslow, "original loop (checkpointed)"); b_ = timed(fastm, "fused loop (checkpointed)"); c_ = timed(pm, "PERSISTENT kernel")
        print(f"SPEEDUP of the persistent kernel: {a / c_:.1f}x over the original loop, {b_ / c_:.1f}x over the fused loop", flush=True)
    except Exception:
        traceback.print_exc(); print("CATEST FAILED", flush=True)


def profile():
    """python stream.py caprof : time forward kernel / backward kernel / batched gradients for every tile variant, check them against each other"""
    import time, traceback
    try:
        dev = "cuda"; torch.manual_seed(0); B, T = 16, 600
        torch.backends.cudnn.allow_tf32 = True; torch.backends.cudnn.benchmark = True
        inp = torch.randn(B, T, C, G, G, device=dev); wk = torch.randn(C, C, 5, 5, 5, device=dev) * 0.15; gain = 1 + 0.3 * torch.randn(1, C, G, G, G, device=dev); bias = 0.2 * torch.randn(1, C, G, G, G, device=dev); alpha = (0.25 + 0.05 * torch.rand(C, device=dev))
        gm = torch.randn(B, T, 1728, device=dev) * 0.01; gh = torch.randn(B, T, 1728, device=dev) * 0.01
        def tm(f, n=3):
            f(); torch.cuda.synchronize(); t0 = time.time()
            for _ in range(n): r = f()
            torch.cuda.synchronize(); return (time.time() - t0) / n, r
        ref = None
        for var in VARIANTS:
            VARIANT[0] = var
            try:
                _load(var); tf, (xs, cv, om, oh) = tm(lambda: fwd_cuda(inp, wk, gain, bias, alpha)); tb, Gs = tm(lambda: adj_cuda(wk, gain, alpha, xs, gm, gh))
                if ref is None: ref = (xs.clone(), Gs.clone()); diff = "(reference variant)"
                else: diff = f"max |dx| vs first variant {float((xs - ref[0]).abs().max()):.1e}, max |dg| {float((Gs - ref[1]).abs().max()):.1e}"
                print(f"variant {var}: forward kernel {tf * 1000:.0f} ms | backward kernel {tb * 1000:.0f} ms | {diff}", flush=True)
            except Exception as e: print(f"variant {var}: FAILED {str(e)[:200]}", flush=True)
        best = min(((tm(lambda: fwd_cuda(inp, wk, gain, bias, alpha))[0] if (VARIANT.__setitem__(0, v) or _load(v) or True) else 0), v) for v in VARIANTS)[1]; VARIANT[0] = best; _load(best); print('fastest forward variant:', best, flush=True)
        tf, (xs, cv, om, oh) = tm(lambda: fwd_cuda(inp, wk, gain, bias, alpha)); tb, Gs = tm(lambda: adj_cuda(wk, gain, alpha, xs, gm, gh))
        tk, _ = tm(lambda: bulk_grads(Gs, xs, cv, inp, wk, gain, bias, alpha), n=2)
        print(f"batched parameter gradients (tf32 convs): {tk * 1000:.0f} ms   | whole training step ~ fwd {tf * 1000:.0f} + bwd {tb * 1000:.0f} + bulk {tk * 1000:.0f} = {(tf + tb + tk) * 1000:.0f} ms", flush=True)
        for tb_ in (16, 48, 96):
            for tf32 in (True, False):
                torch.backends.cudnn.allow_tf32 = tf32; tim = {}; bulk_grads(Gs, xs, cv, inp, wk, gain, bias, alpha, tb=tb_); tim = {}; bulk_grads(Gs, xs, cv, inp, wk, gain, bias, alpha, tb=tb_, tim=tim)
                print(f"   bulk chunk {tb_} tf32={tf32}: elementwise {tim['elementwise'] * 1000:.0f} ms + weight-gradient conv {tim['wgrad_conv'] * 1000:.0f} ms", flush=True)
        torch.backends.cudnn.allow_tf32 = False; tk2, _ = tm(lambda: bulk_grads(Gs, xs, cv, inp, wk, gain, bias, alpha), n=1); print(f"   (same with full fp32 convs: {tk2 * 1000:.0f} ms)", flush=True)
    except Exception:
        traceback.print_exc(); print("CAPROF FAILED", flush=True)
