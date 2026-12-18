"""pipes_fast3: version 3 of the persistent pipes kernels (same equations and layouts as pipes_fast v2).

What changed against v2 (the kernels were limited by memory latency + register pressure, not by arithmetic):
  * SOFTWARE PIPELINING: the loads for the next moment (h, dx, x) are issued before this moment's arithmetic, so the memory time hides behind it
    (v2 loaded, waited, computed, stored: the two phases added up).
  * the backward carries h(t) over from the previous iteration instead of loading it twice;
  * the biases live in shared memory (36 registers freed for the prefetch).
Selected with  pipes_fast.IMPL[0] = 3  (stream.py --fast_impl 3)."""
import ctypes, os
import torch
import pipes_fast as pf

_PRE = pf.CUDA_SRC2[:pf.CUDA_SRC2.index('extern "C" __global__')]            # defines, hash, bf16 packing, warp sums, nbmask, STEN

_KER = r'''
#ifndef ABL
#define ABL 0
#endif
extern "C" __global__ void __launch_bounds__(N, 1)
pf3_forward(float* __restrict__ x, const float* __restrict__ u, float* __restrict__ h, const float4* __restrict__ Wt, const float* __restrict__ bd,
            const float4* __restrict__ P4, const float* __restrict__ bp, const float* __restrict__ cellp, int T, int first, float spont, unsigned int seed, float amin)
{
    extern __shared__ float4 sm4[];
    float4* Xs = sm4; float4* Ws = Xs + (N + 1) * C4; float4* Ps = Ws + 27 * C4; float4* Bs = Ps + 2 * C * C4;
    const int b = blockIdx.x, cell = threadIdx.x;                         // one thread per cell of the grid
    for (int i = cell; i < 27 * C4; i += N) Ws[i] = Wt[i];
    for (int i = cell; i < 2 * C * C4; i += N) Ps[i] = P4[i];
    if (cell < C4) Xs[N * C4 + cell] = make_float4(0.f, 0.f, 0.f, 0.f);
    { float* Bf = (float*)Bs; if (cell < C) Bf[cell] = bd[cell]; if (cell < 2 * C) Bf[C + cell] = bp[cell]; }
    const int zc = cell / (G * G), yc = (cell / G) % G, xc = cell % G; const unsigned int mask = nbmask(cell);
    float hv[C], cp[C], xn[C];
    #pragma unroll
    for (int c = 0; c < C; c++) { hv[c] = 0.f; cp[c] = cellp[c * N + cell]; }
    #pragma unroll
    for (int c = 0; c < C; c++) {                                          // the input of moment 0
        const size_t base0 = (size_t)b * T * C;
        xn[c] = first ? ((zc == 0) ? u[(base0 + c) * (G * G) + yc * G + xc] : 0.f) : x[(base0 + c) * N + cell];
    }
    __syncthreads();
    const float* bpf = (const float*)(Bs + C4);
    for (int t = 0; t < T; t++) {
        const size_t base = ((size_t)b * T + t) * C;
        float xv[C];
        #pragma unroll
        for (int c = 0; c < C; c++) {
            float val = xn[c];
            if (first && spont > 0.f) {                                   // spontaneous firing: 1% of the signals get a random kick of size spont
                const unsigned int h1 = hash32(seed ^ hash32((unsigned int)((base + c) * N + cell)));
                if ((h1 >> 8) * (1.0f / 16777216.0f) < 0.01f) {
                    const unsigned int h2 = hash32(h1 + 0x9e3779b9U), h3 = hash32(h2 + 0x85ebca6bU);
                    val += spont * sqrtf(-2.f * logf(((h2 >> 8) + 1) * (1.0f / 16777217.0f))) * cosf(6.2831853f * (h3 >> 8) * (1.0f / 16777216.0f));
                }
            }
            xv[c] = val;
        }
        #pragma unroll
        for (int q = 0; q < C4; q++) Xs[cell * C4 + q] = make_float4(xv[4 * q], xv[4 * q + 1], xv[4 * q + 2], xv[4 * q + 3]);
        if (t + 1 < T) {                                                  // fetch the next moment's input while this one is computed
            const size_t basen = base + C;
            #pragma unroll
            for (int c = 0; c < C; c++) xn[c] = first ? ((zc == 0) ? u[(basen + c) * (G * G) + yc * G + xc] : 0.f) : x[(basen + c) * N + cell];
        }
        __syncthreads();
        float4 y4[C4];
        #pragma unroll
        for (int q = 0; q < C4; q++) y4[q] = Bs[q];
        #pragma unroll
        STEN(y4, Xs, 1)
        #pragma unroll
        for (int c = 0; c < C; c++) {
            float z0 = bpf[c], z1 = bpf[C + c];
            #pragma unroll
            for (int q = 0; q < C4; q++) { z0 += dot4(Ps[c * C4 + q], y4[q]); z1 += dot4(Ps[(C + c) * C4 + q], y4[q]); }
            const float v = sigm(z1);
            const float hn = fmaxf(v, amin) * hv[c] + (1.f - v) * (z0 + cp[c]);
            hv[c] = hn;
            const size_t idx = (base + c) * N + cell;
            h[idx] = hn; x[idx] = xv[c] + tanhf(hn);
        }
        __syncthreads();
    }
}

extern "C" __global__ void __launch_bounds__(N, 1)
pf3_backward(float* __restrict__ x, float* __restrict__ dx, const float* __restrict__ h, const float4* __restrict__ Wt, const float* __restrict__ bd,
             const float4* __restrict__ P4, const float4* __restrict__ Pt4, const float* __restrict__ bp, const float* __restrict__ cellp,
             float* gDwT, float* gbd, float* gP, float* gbp, float* gcell, int T, float amin)
{
    extern __shared__ float4 sm4[];
    float4* Xs = sm4; float4* DY = Xs + (N + 1) * C4;
    uint2* DZ = (uint2*)(DY + (N + 1) * C4); uint2* YS = DZ + N * 2 * C4;                 // bfloat16, four per load
    float4* Ws = (float4*)(YS + N * C4); float4* Ps = Ws + 27 * C4; float4* Pt = Ps + 2 * C * C4; float4* Bs = Pt + C * 2 * C4; float* ACC = (float*)(Bs + 3 * C4);
    const int b = blockIdx.x, cell = threadIdx.x, warp = cell >> 5, lane = cell & 31;
    for (int i = cell; i < 27 * C4; i += N) Ws[i] = Wt[i];
    for (int i = cell; i < 2 * C * C4; i += N) { Ps[i] = P4[i]; Pt[i] = Pt4[i]; }
    for (int i = cell; i < NACC; i += N) ACC[i] = 0.f;
    if (cell < C4) { Xs[N * C4 + cell] = make_float4(0.f, 0.f, 0.f, 0.f); DY[N * C4 + cell] = make_float4(0.f, 0.f, 0.f, 0.f); }
    { float* Bf = (float*)Bs; if (cell < C) Bf[cell] = bd[cell]; if (cell < 2 * C) Bf[C + cell] = bp[cell]; }
    const unsigned int mask = nbmask(cell);
    float cp[C], carry[C], gc[C];
    float hh[C], hp[C], dxn[C], xr[C];                                    // this moment: h(t), h(t-1), dL/dx(t), x(t) (already fetched)
    #pragma unroll
    for (int c = 0; c < C; c++) { carry[c] = 0.f; gc[c] = 0.f; cp[c] = cellp[c * N + cell]; }
    #pragma unroll
    for (int c = 0; c < C; c++) {                                          // moment T-1
        const size_t idx = (((size_t)b * T + (T - 1)) * C + c) * N + cell;
        hh[c] = h[idx]; hp[c] = (T > 1) ? h[idx - (size_t)C * N] : 0.f; dxn[c] = dx[idx]; xr[c] = x[idx];
    }
    __syncthreads();
    const float* bpf = (const float*)(Bs + C4);
    for (int t = T - 1; t >= 0; t--) {
        const size_t base = ((size_t)b * T + t) * C;
        float th[C], xl[C];
        #pragma unroll
        for (int c = 0; c < C; c++) { th[c] = tanhf(hh[c]); xl[c] = xr[c] - th[c];
            #if !(ABL & 8)
            x[(base + c) * N + cell] = xl[c];
            #endif
        }
        #pragma unroll
        for (int q = 0; q < C4; q++) Xs[cell * C4 + q] = make_float4(xl[4 * q], xl[4 * q + 1], xl[4 * q + 2], xl[4 * q + 3]);
        __syncthreads();
        float4 y4[C4];
        #pragma unroll
        for (int q = 0; q < C4; q++) y4[q] = Bs[q];
        #if !(ABL & 4)
        #pragma unroll
        STEN(y4, Xs, 1)
        #endif
        float dz[2 * C];
        #pragma unroll
        for (int c = 0; c < C; c++) {
            float z0 = bpf[c], z1 = bpf[C + c];
            #pragma unroll
            for (int q = 0; q < C4; q++) { z0 += dot4(Ps[c * C4 + q], y4[q]); z1 += dot4(Ps[(C + c) * C4 + q], y4[q]); }
            const float g = dxn[c] * (1.f - th[c] * th[c]) + carry[c];        // dL/dh_t
            const float v = sigm(z1);
            carry[c] = fmaxf(v, amin) * g;                                    // what flows back to h_(t-1)
            const float dv = g * hp[c] - g * (z0 + cp[c]);                    // straight through the clamp, as the PyTorch path learns
            const float d0 = g * (1.f - v), d1 = dv * v * (1.f - v);
            gc[c] += d0; dz[c] = d0; dz[C + c] = d1;
        }
        #pragma unroll
        for (int q = 0; q < 2 * C4; q++) DZ[cell * 2 * C4 + q] = pack4(dz[4 * q], dz[4 * q + 1], dz[4 * q + 2], dz[4 * q + 3]);
        #pragma unroll
        for (int q = 0; q < C4; q++) YS[cell * C4 + q] = pack4(y4[q].x, y4[q].y, y4[q].z, y4[q].w);
        float dy[C];
        {
            float4 d4[2 * C4];
            #pragma unroll
            for (int q = 0; q < 2 * C4; q++) d4[q] = make_float4(dz[4 * q], dz[4 * q + 1], dz[4 * q + 2], dz[4 * q + 3]);
            #pragma unroll
            for (int j = 0; j < C; j++) { float s = 0.f;
                #pragma unroll
                for (int q = 0; q < 2 * C4; q++) s += dot4(Pt[j * 2 * C4 + q], d4[q]);
                dy[j] = s; }
        }
        #pragma unroll
        for (int q = 0; q < C4; q++) DY[cell * C4 + q] = make_float4(dy[4 * q], dy[4 * q + 1], dy[4 * q + 2], dy[4 * q + 3]);
        float hq[C], dxq[C], xq[C];                                       // moment t-1: fetched now (few registers are busy), used in the next iteration
        #pragma unroll
        for (int c = 0; c < C; c++) { hq[c] = 0.f; dxq[c] = 0.f; xq[c] = 0.f; }
        if (t > 0) {
            #pragma unroll
            for (int c = 0; c < C; c++) {
                const size_t iq = (base - C + c) * N + cell;
                #if ABL & 8
                dxq[c] = 0.001f * c; xq[c] = 0.1f * c; hq[c] = 0.2f - 0.01f * c;
                #else
                dxq[c] = dx[iq]; xq[c] = x[iq]; if (t > 1) hq[c] = h[iq - (size_t)C * N];
                #endif
            }
        }
        __syncthreads();
        // weight gradients of this moment: each warp of 32 threads sums whole 4-wide blocks over the grid together (shuffle reduction)
        #if !(ABL & 1)
        for (int item = warp; item < NITEMS; item += N / 32) {
            if (item < NA) {                                              // depthwise weights: 4 channels x 1 tap
                const int tap = item / C4, q = item % C4, dzz = tap / 9 - 1, dyy = (tap / 3) % 3 - 1, dxx = tap % 3 - 1, off = dzz * G * G + dyy * G + dxx;
                float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
                for (int cl = lane; cl < N; cl += 32) {
                    const int a = cl / (G * G) + dzz, bb = (cl / G) % G + dyy, cc = cl % G + dxx;
                    const int nb = ((unsigned)a < (unsigned)G && (unsigned)bb < (unsigned)G && (unsigned)cc < (unsigned)G) ? cl + off : N;
                    madd4(s, DY[cl * C4 + q], Xs[nb * C4 + q]);
                }
                s = wred4(s);
                if (lane == 0) { float* A = ACC + tap * C + 4 * q; A[0] += s.x; A[1] += s.y; A[2] += s.z; A[3] += s.w; }
            } else if (item < NA + NB) {                                  // pointwise weights: a 4 x 4 block
                const int j = item - NA, qo = j / C4, qc = j % C4;
                float4 s0 = make_float4(0.f, 0.f, 0.f, 0.f), s1 = s0, s2 = s0, s3 = s0;
                for (int cl = lane; cl < N; cl += 32) {
                    const float4 a = unpack4(DZ[cl * 2 * C4 + qo]), bb = unpack4(YS[cl * C4 + qc]);
                    s0.x += a.x * bb.x; s0.y += a.x * bb.y; s0.z += a.x * bb.z; s0.w += a.x * bb.w;
                    s1.x += a.y * bb.x; s1.y += a.y * bb.y; s1.z += a.y * bb.z; s1.w += a.y * bb.w;
                    s2.x += a.z * bb.x; s2.y += a.z * bb.y; s2.z += a.z * bb.z; s2.w += a.z * bb.w;
                    s3.x += a.w * bb.x; s3.y += a.w * bb.y; s3.z += a.w * bb.z; s3.w += a.w * bb.w;
                }
                s0 = wred4(s0); s1 = wred4(s1); s2 = wred4(s2); s3 = wred4(s3);
                if (lane == 0) {
                    float* A = ACC + 27 * C + (4 * qo) * C + 4 * qc;
                    A[0] += s0.x; A[1] += s0.y; A[2] += s0.z; A[3] += s0.w; A += C; A[0] += s1.x; A[1] += s1.y; A[2] += s1.z; A[3] += s1.w; A += C;
                    A[0] += s2.x; A[1] += s2.y; A[2] += s2.z; A[3] += s2.w; A += C; A[0] += s3.x; A[1] += s3.y; A[2] += s3.z; A[3] += s3.w;
                }
            } else if (item < NA + NB + NCC) {                            // pointwise bias
                const int qo = item - NA - NB; float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
                for (int cl = lane; cl < N; cl += 32) { const float4 a = unpack4(DZ[cl * 2 * C4 + qo]); s.x += a.x; s.y += a.y; s.z += a.z; s.w += a.w; }
                s = wred4(s);
                if (lane == 0) { float* A = ACC + 27 * C + 2 * C * C + 4 * qo; A[0] += s.x; A[1] += s.y; A[2] += s.z; A[3] += s.w; }
            } else {                                                      // depthwise bias
                const int q = item - NA - NB - NCC; float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
                for (int cl = lane; cl < N; cl += 32) { const float4 a = DY[cl * C4 + q]; s.x += a.x; s.y += a.y; s.z += a.z; s.w += a.w; }
                s = wred4(s);
                if (lane == 0) { float* A = ACC + 27 * C + 2 * C * C + 2 * C + 4 * q; A[0] += s.x; A[1] += s.y; A[2] += s.z; A[3] += s.w; }
            }
        }
        #endif
        // dL/dx_l = dL/dx_(l+1) (straight-through flow) + the pipes run backwards
        float4 gx[C4];
        #pragma unroll
        for (int q = 0; q < C4; q++) gx[q] = make_float4(dxn[4 * q], dxn[4 * q + 1], dxn[4 * q + 2], dxn[4 * q + 3]);
        #if !(ABL & 2)
        #pragma unroll
        STEN(gx, DY, -1)
        #endif
        #pragma unroll
        for (int q = 0; q < C4; q++) {
            #if !(ABL & 8)
            dx[(base + 4 * q) * N + cell] = gx[q].x; dx[(base + 4 * q + 1) * N + cell] = gx[q].y; dx[(base + 4 * q + 2) * N + cell] = gx[q].z; dx[(base + 4 * q + 3) * N + cell] = gx[q].w;
            #else
            if (gx[q].x == 12345.f) dx[(base + 4 * q) * N + cell] = gx[q].x + gx[q].y + gx[q].z + gx[q].w;
            #endif
        }
        #pragma unroll
        for (int c = 0; c < C; c++) { hh[c] = hp[c]; hp[c] = hq[c]; dxn[c] = dxq[c]; xr[c] = xq[c]; }      // the fetched moment becomes the current one
        __syncthreads();
    }
    #pragma unroll
    for (int c = 0; c < C; c++) atomicAdd(&gcell[c * N + cell], gc[c]);
    for (int i = cell; i < NACC; i += N) {
        const float v = ACC[i];
        if (i < 27 * C) atomicAdd(&gDwT[i], v);
        else if (i < 27 * C + 2 * C * C) atomicAdd(&gP[i - 27 * C], v);
        else if (i < 27 * C + 2 * C * C + 2 * C) atomicAdd(&gbp[i - 27 * C - 2 * C * C], v);
        else atomicAdd(&gbd[i - 27 * C - 2 * C * C - 2 * C], v);
    }
}
'''
CUDA_SRC3 = _PRE + _KER


def shared_bytes3(C, G, back):
    return pf.shared_bytes2(C, G, back) + 3 * (C // 4) * 16                  # + the biases


def load3(C, G):
    import ca_persistent as cap
    key = (C, G, "v3")
    if key in pf._MOD: return pf._MOD[key]
    torch.cuda.init(); torch.zeros(1, device="cuda")
    maj, mnr = torch.cuda.get_device_capability(); cub, log = cap.compile_cubin(f"sm_{maj}{mnr}", CUDA_SRC3.replace("__C__", str(C)).replace("__G__", str(G)))
    cu = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")
    mod = ctypes.c_void_p(); r = cu.cuModuleLoadData(ctypes.byref(mod), cub)
    if r: raise RuntimeError(f"cuModuleLoadData failed: {r}")
    fns = []
    for name, back in (("pf3_forward", False), ("pf3_backward", True)):
        f = ctypes.c_void_p(); r = cu.cuModuleGetFunction(ctypes.byref(f), mod, name.encode())
        if r: raise RuntimeError(f"cuModuleGetFunction {name}: {r}")
        r = cu.cuFuncSetAttribute(f, 8, ctypes.c_int(shared_bytes3(C, G, back)))
        if r: raise RuntimeError(f"cuFuncSetAttribute(max dynamic shared {shared_bytes3(C, G, back)}) failed: {r}")
        fns.append(f)
    pf._MOD[key] = (fns[0], fns[1], cu, mod)
    return pf._MOD[key]


def layer_fwd_cuda3(x, u, h, p, first, spont, seed, amin, G):
    Dw, bd, P, bp, cellp = p; B, T, C = x.shape[:3]; fwd, _, cu, _m = load3(C, G); Wt = Dw.t().contiguous()
    pf._launch(cu, fwd, B, G ** 3, shared_bytes3(C, G, False), [x, u, h, Wt, bd, P, bp, cellp, int(T), int(first), float(spont), ctypes.c_uint(seed & 0xFFFFFFFF), float(amin)])


def layer_bwd_cuda3(x, dx, h, p, g, amin, G):
    Dw, bd, P, bp, cellp = p; B, T, C = x.shape[:3]; _, bwd, cu, _m = load3(C, G); Wt = Dw.t().contiguous(); Pt = P.t().contiguous(); gDwT = torch.zeros_like(Wt)
    pf._launch(cu, bwd, B, G ** 3, shared_bytes3(C, G, True), [x, dx, h, Wt, bd, P, Pt, bp, cellp, gDwT, g[1], g[2], g[3], g[4], int(T), float(amin)])
    g[0] += gDwT.t()


def compare(G=8, C=12, B=3, T=40, seed=0, dev="cuda"):
    """v3 against v2 on random data, layer by layer: forward (first layer with spontaneous firing, and a later one) and backward"""
    torch.manual_seed(seed); N = G ** 3
    ps = [torch.randn(C, 27, device=dev) * 0.1, torch.randn(C, device=dev) * 0.1, torch.randn(2 * C, C, device=dev) * 0.2, torch.randn(2 * C, device=dev) * 0.1, torch.randn(C, N, device=dev) * 0.1]
    u = torch.randn(B, T, C, G, G, device=dev); base = torch.randn(B, T, C, N, device=dev) * 0.5; dx0 = torch.randn(B, T, C, N, device=dev) * 0.01
    res = {}
    for impl in (2, 3):
        fw, bw = pf._fns("cuda", impl)
        for first in (True, False):
            x = torch.zeros_like(base) if first else base.clone(); h = torch.empty_like(base)
            fw(x, u, h, ps, first, 0.03 if first else 0.0, 12345, 0.05, G); torch.cuda.synchronize()
            xf, hf = x.clone(), h.clone(); dx = dx0.clone(); g = [torch.zeros_like(q) for q in ps]
            bw(x, dx, h, ps, g, 0.05, G); torch.cuda.synchronize()
            res[(impl, first)] = dict(x=xf, h=hf, xb=x.clone(), dx=dx.clone(), gDw=g[0], gbd=g[1], gP=g[2], gbp=g[3], gcell=g[4])
    for first in (True, False):
        worst = {}
        for k in res[(2, first)]:
            a, b = res[(2, first)][k], res[(3, first)][k]
            worst[k] = float((a - b).abs().max() / a.abs().max().clamp(min=1e-12))
        print(f"  v3 vs v2 ({'first layer, spont' if first else 'later layer'}): " + ", ".join(f"{k} {v:.1e}" for k, v in worst.items()), flush=True)


def ablate(G=8, C=12, B=16, T=640, dev="cuda"):
    """time the backward kernel with parts switched off (diagnostic): where do the ~21 ms per layer go?
    bit 1 = no weight-gradient phase, 2 = no transposed stencil (gx), 4 = no recomputed stencil, 8 = no global memory traffic (loads/stores)"""
    import time, ca_persistent as cap
    torch.manual_seed(0); N = G ** 3
    ps = [torch.randn(C, 27, device=dev) * 0.05, torch.randn(C, device=dev) * 0.05, torch.randn(2 * C, C, device=dev) * 0.1, torch.randn(2 * C, device=dev) * 0.05, torch.randn(C, N, device=dev) * 0.05]
    x = torch.randn(B, T, C, N, device=dev) * 0.1; h = torch.randn_like(x) * 0.1; dxr = torch.randn_like(x) * 1e-3
    cu = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1"); maj, mnr = torch.cuda.get_device_capability()
    Dw, bd, P, bp, cellp = ps; Wt = Dw.t().contiguous(); Pt = P.t().contiguous(); out = {}
    names = ((1, "no weight-grads"), (2, "no gx stencil"), (4, "no recompute stencil"), (8, "no memory"))
    for abl in (0, 1, 2, 4, 8, 3, 5, 9, 7, 15):
        cub, log = cap.compile_cubin(f"sm_{maj}{mnr}", "#define ABL " + str(abl) + chr(10) + CUDA_SRC3.replace("__C__", str(C)).replace("__G__", str(G)))
        mod = ctypes.c_void_p(); assert cu.cuModuleLoadData(ctypes.byref(mod), cub) == 0
        f = ctypes.c_void_p(); assert cu.cuModuleGetFunction(ctypes.byref(f), mod, b"pf3_backward") == 0
        assert cu.cuFuncSetAttribute(f, 8, ctypes.c_int(shared_bytes3(C, G, True))) == 0
        g = [torch.zeros_like(q) for q in ps]; gDwT = torch.zeros_like(Wt)
        def run(): pf._launch(cu, f, B, N, shared_bytes3(C, G, True), [x, dxr, h, Wt, bd, P, Pt, bp, cellp, gDwT, g[1], g[2], g[3], g[4], int(T), 0.05])
        run(); torch.cuda.synchronize(); t0 = time.time()
        for _ in range(3): run()
        torch.cuda.synchronize(); out[abl] = (time.time() - t0) / 3 * 1000
        print(f"  backward kernel ablation {abl:2d} ({'+'.join(n for b_, n in names if abl & b_) or 'full'}): {out[abl]:.1f} ms", flush=True)
