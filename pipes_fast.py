"""FAST PIPES CORE: the pipes-and-valves brain as persistent GPU kernels, one per layer.

Why: the PyTorch path spends its time moving data (native depthwise conv3d alone ~40% of a training step, then cumprod scans, flips,
concatenations and elementwise passes, all through main memory, plus checkpoint recompute).  Here each stream gets one GPU block that walks
its time line once per layer: the neighbourhood sits in shared memory, the valve state h in registers, and only h and the layer output go to
memory.  The backward kernel runs the ADJOINT in reverse time and accumulates every weight gradient itself; it rebuilds each layer's input from
its output and h (x_l = x_(l+1) - tanh h_l), so nothing else has to be stored and no checkpointing is needed.

Same equations as pipes.StreamPipe._chunk (valves clamped to >= amin inside the recurrence, as scan_cumprod does).  A pure-torch twin with the
same algorithm runs on any device (backend 'torch') and is checked against ordinary autograd; `python stream.py pfast` checks the CUDA kernels
against it on the GPU and times both.

Supported: separable 3x3x3 pipes (dw 'conv'), every layer at rate 1, mouth 'mean', no eyes, C <= 12.  Anything else falls back to PyTorch."""
import ctypes, math, os, sys, time
import torch, torch.nn as nn, torch.nn.functional as F

CUDA_SRC = r'''
#define C __C__
#define G __G__
#define N (G*G*G)
#define NT __NT__
#define CPT __CPT__
#define NTAP 27
#define NR (C*NTAP + 2*C*C + 2*C + C)
#define PER ((NR + NT - 1) / NT)

__device__ __forceinline__ unsigned int hash32(unsigned int x){ x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16; return x; }
__device__ __forceinline__ float sigm(float z){ return 1.0f / (1.0f + expf(-z)); }
// bfloat16 in shared memory (no headers needed): keeps the full float range, so tiny gradients survive
__device__ __forceinline__ unsigned short f2b(float f){ unsigned int u = __float_as_uint(f); u += 0x7fffU + ((u >> 16) & 1U); return (unsigned short)(u >> 16); }
__device__ __forceinline__ float b2f(unsigned short h){ return __uint_as_float(((unsigned int)h) << 16); }

#define CELLS int zc[CPT], yc[CPT], xc[CPT]; \
    for (int k = 0; k < CPT; k++) { const int cell = tid + k * NT; zc[k] = cell / (G * G); yc[k] = (cell / G) % G; xc[k] = cell % G; }

// y = depthwise 3x3x3 of Xs (+ bias already in yv)
#define STENCIL(OUT, SRC, SIGN) \
    for (int dz = -1; dz <= 1; dz++) for (int dy = -1; dy <= 1; dy++) for (int dx = -1; dx <= 1; dx++) { \
        const int tap = ((dz + 1) * 3 + (dy + 1)) * 3 + (dx + 1); \
        int nb[CPT]; bool ok[CPT]; bool any = false; \
        for (int k = 0; k < CPT; k++) { const int zz = zc[k] + SIGN * dz, yy = yc[k] + SIGN * dy, xx = xc[k] + SIGN * dx; \
            ok[k] = ((unsigned)zz < (unsigned)G) && ((unsigned)yy < (unsigned)G) && ((unsigned)xx < (unsigned)G); \
            nb[k] = ok[k] ? (zz * G * G + yy * G + xx) : 0; any = any || ok[k]; } \
        if (!any) continue; \
        _Pragma("unroll") \
        for (int c = 0; c < C; c++) { const float w = Ws[c * NTAP + tap]; \
            for (int k = 0; k < CPT; k++) OUT[k][c] += w * (ok[k] ? SRC[c * N + nb[k]] : 0.f); } }

extern "C" __global__ void __launch_bounds__(NT, 1)
pf_forward(float* __restrict__ x, const float* __restrict__ u, float* __restrict__ h, const float* __restrict__ Dw, const float* __restrict__ bd,
           const float* __restrict__ P, const float* __restrict__ bp, const float* __restrict__ cellp, int T, int first, float spont, unsigned int seed, float amin)
{
    extern __shared__ float sm[];
    float* Xs = sm; float* Ws = Xs + C * N; float* Ps = Ws + C * NTAP;
    const int b = blockIdx.x, tid = threadIdx.x;
    for (int i = tid; i < C * NTAP; i += NT) Ws[i] = Dw[i];
    for (int i = tid; i < 2 * C * C; i += NT) Ps[i] = P[i];
    CELLS
    float hv[CPT][C], cp[CPT][C], bdv[C], bp0[C], bp1[C];
    #pragma unroll
    for (int c = 0; c < C; c++) { bdv[c] = bd[c]; bp0[c] = bp[c]; bp1[c] = bp[C + c];
        for (int k = 0; k < CPT; k++) { hv[k][c] = 0.f; cp[k][c] = cellp[c * N + tid + k * NT]; } }
    __syncthreads();
    for (int t = 0; t < T; t++) {
        const size_t base = ((size_t)b * T + t) * C;
        float xv[CPT][C];
        for (int k = 0; k < CPT; k++) {
            const int cell = tid + k * NT;
            #pragma unroll
            for (int c = 0; c < C; c++) {
                float val;
                if (first) {
                    val = (zc[k] == 0) ? u[(base + c) * (G * G) + yc[k] * G + xc[k]] : 0.f;
                    if (spont > 0.f) {                                   // spontaneous firing: 1% of the signals get a random kick of size spont
                        const unsigned int h1 = hash32(seed ^ hash32((unsigned int)((base + c) * N + cell)));
                        if ((h1 >> 8) * (1.0f / 16777216.0f) < 0.01f) {
                            const unsigned int h2 = hash32(h1 + 0x9e3779b9U), h3 = hash32(h2 + 0x85ebca6bU);
                            val += spont * sqrtf(-2.f * logf(((h2 >> 8) + 1) * (1.0f / 16777217.0f))) * cosf(6.2831853f * (h3 >> 8) * (1.0f / 16777216.0f));
                        }
                    }
                } else val = x[(base + c) * N + cell];
                xv[k][c] = val; Xs[c * N + cell] = val;
            }
        }
        __syncthreads();
        float yv[CPT][C];
        for (int k = 0; k < CPT; k++) {
            #pragma unroll
            for (int c = 0; c < C; c++) yv[k][c] = bdv[c];
        }
        STENCIL(yv, Xs, 1)
        #pragma unroll
        for (int c = 0; c < C; c++) {
            float p0[C], p1[C];
            #pragma unroll
            for (int j = 0; j < C; j++) { p0[j] = Ps[c * C + j]; p1[j] = Ps[(C + c) * C + j]; }
            for (int k = 0; k < CPT; k++) {
                float z0 = bp0[c], z1 = bp1[c];
                #pragma unroll
                for (int j = 0; j < C; j++) { z0 += p0[j] * yv[k][j]; z1 += p1[j] * yv[k][j]; }
                const float v = sigm(z1);
                const float hn = fmaxf(v, amin) * hv[k][c] + (1.f - v) * (z0 + cp[k][c]);
                hv[k][c] = hn;
                const size_t idx = (base + c) * N + tid + k * NT;
                h[idx] = hn; x[idx] = xv[k][c] + tanhf(hn);
            }
        }
        __syncthreads();                                                 // everybody has read Xs before it is rewritten
    }
}

// x: in x_(l+1), out x_l.   dx: in dL/dx_(l+1), out dL/dx_l (both in place, one moment at a time).   Parameter gradients are ADDED to g*.
extern "C" __global__ void __launch_bounds__(NT, 1)
pf_backward(float* __restrict__ x, float* __restrict__ dx, const float* __restrict__ h, const float* __restrict__ Dw, const float* __restrict__ bd,
            const float* __restrict__ P, const float* __restrict__ bp, const float* __restrict__ cellp,
            float* gDw, float* gbd, float* gP, float* gbp, float* gcell, int T, float amin)
{
    extern __shared__ float sm[];
    float* Xs = sm; float* DY = Xs + C * N; unsigned short* DZ = (unsigned short*)(DY + C * N); unsigned short* YS = DZ + 2 * C * N;
    float* Ws = (float*)(YS + C * N); float* Ps = Ws + C * NTAP;
    const int b = blockIdx.x, tid = threadIdx.x;
    for (int i = tid; i < C * NTAP; i += NT) Ws[i] = Dw[i];
    for (int i = tid; i < 2 * C * C; i += NT) Ps[i] = P[i];
    CELLS
    float cp[CPT][C], carry[CPT][C], gc[CPT][C], bdv[C], bp0[C], bp1[C], acc[PER];
    #pragma unroll
    for (int c = 0; c < C; c++) { bdv[c] = bd[c]; bp0[c] = bp[c]; bp1[c] = bp[C + c];
        for (int k = 0; k < CPT; k++) { carry[k][c] = 0.f; gc[k][c] = 0.f; cp[k][c] = cellp[c * N + tid + k * NT]; } }
    for (int r = 0; r < PER; r++) acc[r] = 0.f;
    __syncthreads();
    for (int t = T - 1; t >= 0; t--) {
        const size_t base = ((size_t)b * T + t) * C;
        float hv[CPT][C], dxn[CPT][C];
        for (int k = 0; k < CPT; k++) {
            const int cell = tid + k * NT;
            #pragma unroll
            for (int c = 0; c < C; c++) {
                const size_t idx = (base + c) * N + cell;
                const float hh = h[idx]; hv[k][c] = hh; dxn[k][c] = dx[idx];
                const float xl = x[idx] - tanhf(hh); x[idx] = xl; Xs[c * N + cell] = xl;
            }
        }
        __syncthreads();
        float yv[CPT][C];
        for (int k = 0; k < CPT; k++) {
            #pragma unroll
            for (int c = 0; c < C; c++) yv[k][c] = bdv[c];
        }
        STENCIL(yv, Xs, 1)
        float dzv[CPT][2 * C];
        #pragma unroll
        for (int c = 0; c < C; c++) {
            float p0[C], p1[C];
            #pragma unroll
            for (int j = 0; j < C; j++) { p0[j] = Ps[c * C + j]; p1[j] = Ps[(C + c) * C + j]; }
            for (int k = 0; k < CPT; k++) {
                const int cell = tid + k * NT;
                float z0 = bp0[c], z1 = bp1[c];
                #pragma unroll
                for (int j = 0; j < C; j++) { z0 += p0[j] * yv[k][j]; z1 += p1[j] * yv[k][j]; }
                const float hp = (t > 0) ? h[(base - C + c) * N + cell] : 0.f;
                const float th = tanhf(hv[k][c]);
                const float g = dxn[k][c] * (1.f - th * th) + carry[k][c];       // dL/dh_t
                const float v = sigm(z1);
                carry[k][c] = fmaxf(v, amin) * g;                                // what flows back to h_(t-1)
                const float dv = g * hp - g * (z0 + cp[k][c]);                  // straight through the clamp, exactly as the PyTorch path (LinScan) learns
                const float d0 = g * (1.f - v), d1 = dv * v * (1.f - v);
                gc[k][c] += d0; dzv[k][c] = d0; dzv[k][C + c] = d1;
                DZ[c * N + cell] = f2b(d0); DZ[(C + c) * N + cell] = f2b(d1); YS[c * N + cell] = f2b(yv[k][c]);
            }
        }
        float dyv[CPT][C];
        for (int k = 0; k < CPT; k++) {
            #pragma unroll
            for (int j = 0; j < C; j++) dyv[k][j] = 0.f;
        }
        #pragma unroll
        for (int o = 0; o < 2 * C; o++) {
            #pragma unroll
            for (int j = 0; j < C; j++) { const float w = Ps[o * C + j]; for (int k = 0; k < CPT; k++) dyv[k][j] += w * dzv[k][o]; }
        }
        for (int k = 0; k < CPT; k++) {
            #pragma unroll
            for (int c = 0; c < C; c++) DY[c * N + tid + k * NT] = dyv[k][c];
        }
        __syncthreads();
        // weight gradients of this moment: each thread sums one or two entries over the whole grid
        for (int r = 0; r < PER; r++) {
            const int i = tid + r * NT; if (i >= NR) break;
            float s = 0.f;
            if (i < C * NTAP) {
                const int c = i / NTAP, tap = i % NTAP, dz = tap / 9 - 1, dy = (tap / 3) % 3 - 1, dxx = tap % 3 - 1, off = dz * G * G + dy * G + dxx;
                const float* a_ = DY + c * N; const float* b_ = Xs + c * N + off;
                for (int z = (dz < 0 ? 1 : 0); z < (dz > 0 ? G - 1 : G); z++)
                    for (int y = (dy < 0 ? 1 : 0); y < (dy > 0 ? G - 1 : G); y++)
                        for (int q = (dxx < 0 ? 1 : 0); q < (dxx > 0 ? G - 1 : G); q++) { const int cl = z * G * G + y * G + q; s += a_[cl] * b_[cl]; }
            } else if (i < C * NTAP + 2 * C * C) {
                const int j = i - C * NTAP, o = j / C, c = j % C; const unsigned short* a_ = DZ + o * N; const unsigned short* b_ = YS + c * N;
                for (int cl = 0; cl < N; cl++) s += b2f(a_[cl]) * b2f(b_[cl]);
            } else if (i < C * NTAP + 2 * C * C + 2 * C) {
                const unsigned short* a_ = DZ + (i - C * NTAP - 2 * C * C) * N;
                for (int cl = 0; cl < N; cl++) s += b2f(a_[cl]);
            } else {
                const float* a_ = DY + (i - C * NTAP - 2 * C * C - 2 * C) * N;
                for (int cl = 0; cl < N; cl++) s += a_[cl];
            }
            acc[r] += s;
        }
        // dL/dx_l = dL/dx_(l+1) (the straight-through flow) + the pipes run backwards (transposed depthwise)
        STENCIL(dxn, DY, -1)
        for (int k = 0; k < CPT; k++) {
            #pragma unroll
            for (int c = 0; c < C; c++) dx[(base + c) * N + tid + k * NT] = dxn[k][c];
        }
        __syncthreads();
    }
    for (int k = 0; k < CPT; k++) {
        #pragma unroll
        for (int c = 0; c < C; c++) atomicAdd(&gcell[c * N + tid + k * NT], gc[k][c]);
    }
    for (int r = 0; r < PER; r++) {
        const int i = tid + r * NT; if (i >= NR) break;
        if (i < C * NTAP) atomicAdd(&gDw[i], acc[r]);
        else if (i < C * NTAP + 2 * C * C) atomicAdd(&gP[i - C * NTAP], acc[r]);
        else if (i < C * NTAP + 2 * C * C + 2 * C) atomicAdd(&gbp[i - C * NTAP - 2 * C * C], acc[r]);
        else atomicAdd(&gbd[i - C * NTAP - 2 * C * C - 2 * C], acc[r]);
    }
}
'''
VARIANTS = [(1, 512), (2, 256), (4, 128)]                     # (cells per thread, threads per block)
VARIANT = [(1, 512)]
_MOD = {}


def make_src(C, G, cpt, nt): return CUDA_SRC.replace("__C__", str(C)).replace("__G__", str(G)).replace("__NT__", str(nt)).replace("__CPT__", str(cpt))


def shared_bytes(C, G, back):
    N = G ** 3
    return (C * N * 4 * 2 + 2 * C * N * 2 + C * N * 2 if back else C * N * 4) + (C * 27 + 2 * C * C) * 4


def load(C, G, variant=None):
    """compile (once per shape and variant) and return (forward, backward) kernel handles"""
    import ca_persistent as cap
    variant = variant or VARIANT[0]; key = (C, G, variant)
    if key in _MOD: return _MOD[key]
    torch.cuda.init(); torch.zeros(1, device="cuda")
    maj, mnr = torch.cuda.get_device_capability(); cub, log = cap.compile_cubin(f"sm_{maj}{mnr}", make_src(C, G, *variant))
    cu = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")
    mod = ctypes.c_void_p(); r = cu.cuModuleLoadData(ctypes.byref(mod), cub)
    if r: raise RuntimeError(f"cuModuleLoadData failed: {r}")
    fns = []
    for name, back in (("pf_forward", False), ("pf_backward", True)):
        f = ctypes.c_void_p(); r = cu.cuModuleGetFunction(ctypes.byref(f), mod, name.encode())
        if r: raise RuntimeError(f"cuModuleGetFunction {name}: {r}")
        r = cu.cuFuncSetAttribute(f, 8, ctypes.c_int(shared_bytes(C, G, back)))
        if r: raise RuntimeError(f"cuFuncSetAttribute(max dynamic shared {shared_bytes(C, G, back)}) failed: {r}")
        fns.append(f)
    _MOD[key] = (fns[0], fns[1], cu, mod)
    return _MOD[key]


def _launch(cu, fn, blocks, nt, shared, args):
    holders = []
    for a in args:
        if torch.is_tensor(a): holders.append(ctypes.c_void_p(a.data_ptr()))
        elif isinstance(a, ctypes._SimpleCData): holders.append(a)
        elif isinstance(a, int): holders.append(ctypes.c_int(a))
        else: holders.append(ctypes.c_float(a))
    ptrs = (ctypes.c_void_p * len(holders))(*[ctypes.cast(ctypes.byref(h), ctypes.c_void_p) for h in holders])
    r = cu.cuLaunchKernel(fn, blocks, 1, 1, nt, 1, 1, shared, ctypes.c_void_p(torch.cuda.current_stream().cuda_stream), ptrs, None)
    if r: raise RuntimeError(f"cuLaunchKernel failed: {r}")


CUDA_SRC2 = r'''
#define C __C__
#define G __G__
#define C4 (C / 4)
#define N (G * G * G)
#define NA (27 * C4)
#define NB (2 * C4 * C4)
#define NCC (2 * C4)
#define NITEMS (NA + NB + NCC + C4)
#define NACC (27 * C + 2 * C * C + 2 * C + C)
#ifdef PROF
__device__ long long g_prof[32];
#define PINIT __shared__ long long sprof[8]; long long pt0 = clock64(); if (threadIdx.x < 8) sprof[threadIdx.x] = 0;
#define PMARK(i) if (threadIdx.x == 0) { const long long pt1 = clock64(); sprof[i] += pt1 - pt0; pt0 = pt1; }
#define PFLUSH(off) if (blockIdx.x == 0 && threadIdx.x < 8) g_prof[off + threadIdx.x] = sprof[threadIdx.x];
#else
#define PINIT
#define PMARK(i)
#define PFLUSH(off)
#endif

__device__ __forceinline__ unsigned int hash32(unsigned int x){ x ^= x >> 16; x *= 0x7feb352dU; x ^= x >> 15; x *= 0x846ca68bU; x ^= x >> 16; return x; }
__device__ __forceinline__ float sigm(float z){ return 1.0f / (1.0f + expf(-z)); }
__device__ __forceinline__ unsigned int f2b(float f){ unsigned int u = __float_as_uint(f); u += 0x7fffU + ((u >> 16) & 1U); return u >> 16; }
__device__ __forceinline__ uint2 pack4(float a, float b, float c, float d){ return make_uint2(f2b(a) | (f2b(b) << 16), f2b(c) | (f2b(d) << 16)); }
__device__ __forceinline__ float4 unpack4(uint2 v){ return make_float4(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000U), __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xffff0000U)); }
__device__ __forceinline__ void madd4(float4& s, const float4 a, const float4 b){ s.x += a.x * b.x; s.y += a.y * b.y; s.z += a.z * b.z; s.w += a.w * b.w; }
__device__ __forceinline__ float dot4(const float4 a, const float4 b){ return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }
__device__ __forceinline__ float wred(float v){
    #pragma unroll
    for (int s = 16; s > 0; s >>= 1) v += __shfl_down_sync(0xffffffffU, v, s);
    return v; }
__device__ __forceinline__ float4 wred4(float4 v){ v.x = wred(v.x); v.y = wred(v.y); v.z = wred(v.z); v.w = wred(v.w); return v; }
__device__ __forceinline__ unsigned int nbmask(const int cell){
    const int z = cell / (G * G), y = (cell / G) % G, x = cell % G; unsigned int m = 0;
    for (int t = 0; t < 27; t++) { const int a = z + t / 9 - 1, b = y + (t / 3) % 3 - 1, c = x + t % 3 - 1;
        if ((unsigned)a < (unsigned)G && (unsigned)b < (unsigned)G && (unsigned)c < (unsigned)G) m |= 1U << t; }
    return m; }

// out += sum over the 27 taps of w[tap] * src[neighbour], 4 channels per load; outside the grid the neighbour is the all-zero cell N
#define STEN(OUT, SRC, SIGN) \
    for (int tap = 0; tap < 27; tap++) { \
        const int off = (tap / 9 - 1) * G * G + ((tap / 3) % 3 - 1) * G + (tap % 3 - 1); \
        const int nb = ((mask >> ((SIGN) > 0 ? tap : 26 - tap)) & 1U) ? cell + (SIGN) * off : N; \
        for (int q = 0; q < C4; q++) madd4(OUT[q], Ws[tap * C4 + q], SRC[nb * C4 + q]); }

extern "C" __global__ void __launch_bounds__(N, 1)
pf2_forward(float* __restrict__ x, const float* __restrict__ u, float* __restrict__ h, const float4* __restrict__ Wt, const float* __restrict__ bd,
            const float4* __restrict__ P4, const float* __restrict__ bp, const float* __restrict__ cellp, int T, int first, float spont, unsigned int seed, float amin)
{
    extern __shared__ float4 sm4[];
    float4* Xs = sm4; float4* Ws = Xs + (N + 1) * C4; float4* Ps = Ws + 27 * C4;
    const int b = blockIdx.x, cell = threadIdx.x;                         // one thread per cell of the grid
    for (int i = cell; i < 27 * C4; i += N) Ws[i] = Wt[i];
    for (int i = cell; i < 2 * C * C4; i += N) Ps[i] = P4[i];
    if (cell < C4) Xs[N * C4 + cell] = make_float4(0.f, 0.f, 0.f, 0.f);
    PINIT
    const int zc = cell / (G * G), yc = (cell / G) % G, xc = cell % G; const unsigned int mask = nbmask(cell);
    float hv[C], cp[C], bdv[C], bp0[C], bp1[C];
    #pragma unroll
    for (int c = 0; c < C; c++) { hv[c] = 0.f; cp[c] = cellp[c * N + cell]; bdv[c] = bd[c]; bp0[c] = bp[c]; bp1[c] = bp[C + c]; }
    __syncthreads();
    for (int t = 0; t < T; t++) {
        const size_t base = ((size_t)b * T + t) * C;
        float xv[C];
        #pragma unroll
        for (int c = 0; c < C; c++) {
            float val;
            if (first) {
                val = (zc == 0) ? u[(base + c) * (G * G) + yc * G + xc] : 0.f;
                if (spont > 0.f) {                                       // spontaneous firing: 1% of the signals get a random kick of size spont
                    const unsigned int h1 = hash32(seed ^ hash32((unsigned int)((base + c) * N + cell)));
                    if ((h1 >> 8) * (1.0f / 16777216.0f) < 0.01f) {
                        const unsigned int h2 = hash32(h1 + 0x9e3779b9U), h3 = hash32(h2 + 0x85ebca6bU);
                        val += spont * sqrtf(-2.f * logf(((h2 >> 8) + 1) * (1.0f / 16777217.0f))) * cosf(6.2831853f * (h3 >> 8) * (1.0f / 16777216.0f));
                    }
                }
            } else val = x[(base + c) * N + cell];
            xv[c] = val;
        }
        #pragma unroll
        for (int q = 0; q < C4; q++) Xs[cell * C4 + q] = make_float4(xv[4 * q], xv[4 * q + 1], xv[4 * q + 2], xv[4 * q + 3]);
        PMARK(0)
        __syncthreads();
        PMARK(1)
        float4 y4[C4];
        #pragma unroll
        for (int q = 0; q < C4; q++) y4[q] = make_float4(bdv[4 * q], bdv[4 * q + 1], bdv[4 * q + 2], bdv[4 * q + 3]);
        #pragma unroll
        STEN(y4, Xs, 1)
        PMARK(2)
        #pragma unroll
        for (int c = 0; c < C; c++) {
            float z0 = bp0[c], z1 = bp1[c];
            #pragma unroll
            for (int q = 0; q < C4; q++) { z0 += dot4(Ps[c * C4 + q], y4[q]); z1 += dot4(Ps[(C + c) * C4 + q], y4[q]); }
            const float v = sigm(z1);
            const float hn = fmaxf(v, amin) * hv[c] + (1.f - v) * (z0 + cp[c]);
            hv[c] = hn;
            const size_t idx = (base + c) * N + cell;
            h[idx] = hn; x[idx] = xv[c] + tanhf(hn);
        }
        PMARK(3)
        __syncthreads();
        PMARK(4)
    }
    PFLUSH(0)
}

extern "C" __global__ void __launch_bounds__(N, 1)
pf2_backward(float* __restrict__ x, float* __restrict__ dx, const float* __restrict__ h, const float4* __restrict__ Wt, const float* __restrict__ bd,
             const float4* __restrict__ P4, const float4* __restrict__ Pt4, const float* __restrict__ bp, const float* __restrict__ cellp,
             float* gDwT, float* gbd, float* gP, float* gbp, float* gcell, int T, float amin, int wst)
{
    extern __shared__ float4 sm4[];
    float4* Xs = sm4; float4* DY = Xs + (N + 1) * C4;
    uint2* DZ = (uint2*)(DY + (N + 1) * C4); uint2* YS = DZ + N * 2 * C4;                 // bfloat16, four per load
    float4* Ws = (float4*)(YS + N * C4); float4* Ps = Ws + 27 * C4; float4* Pt = Ps + 2 * C * C4; float* ACC = (float*)(Pt + C * 2 * C4);
    const int b = blockIdx.x, cell = threadIdx.x, warp = cell >> 5, lane = cell & 31;
    for (int i = cell; i < 27 * C4; i += N) Ws[i] = Wt[i];
    for (int i = cell; i < 2 * C * C4; i += N) { Ps[i] = P4[i]; Pt[i] = Pt4[i]; }
    for (int i = cell; i < NACC; i += N) ACC[i] = 0.f;
    if (cell < C4) { Xs[N * C4 + cell] = make_float4(0.f, 0.f, 0.f, 0.f); DY[N * C4 + cell] = make_float4(0.f, 0.f, 0.f, 0.f); }
    const unsigned int mask = nbmask(cell);
    PINIT
    float cp[C], carry[C], gc[C], bdv[C], bp0[C], bp1[C];
    #pragma unroll
    for (int c = 0; c < C; c++) { carry[c] = 0.f; gc[c] = 0.f; cp[c] = cellp[c * N + cell]; bdv[c] = bd[c]; bp0[c] = bp[c]; bp1[c] = bp[C + c]; }
    __syncthreads();
    for (int t = T - 1; t >= 0; t--) {
        const size_t base = ((size_t)b * T + t) * C;
        const bool wg = (wst <= 1) || (((t + b) % wst) == 0);               // weight gradients only from every wst-th moment (each stream its own phase), scaled up at the end
        float th[C], hp[C], dxn[C], xl[C];
        #pragma unroll
        for (int c = 0; c < C; c++) {
            const size_t idx = (base + c) * N + cell;
            const float hh = h[idx]; hp[c] = (t > 0) ? h[idx - (size_t)C * N] : 0.f; dxn[c] = dx[idx];
            th[c] = tanhf(hh); xl[c] = x[idx] - th[c]; x[idx] = xl[c];
        }
        #pragma unroll
        for (int q = 0; q < C4; q++) Xs[cell * C4 + q] = make_float4(xl[4 * q], xl[4 * q + 1], xl[4 * q + 2], xl[4 * q + 3]);
        PMARK(0)
        __syncthreads();
        PMARK(1)
        float4 y4[C4];
        #pragma unroll
        for (int q = 0; q < C4; q++) y4[q] = make_float4(bdv[4 * q], bdv[4 * q + 1], bdv[4 * q + 2], bdv[4 * q + 3]);
        #pragma unroll
        STEN(y4, Xs, 1)
        PMARK(2)
        float dz[2 * C];
        #pragma unroll
        for (int c = 0; c < C; c++) {
            float z0 = bp0[c], z1 = bp1[c];
            #pragma unroll
            for (int q = 0; q < C4; q++) { z0 += dot4(Ps[c * C4 + q], y4[q]); z1 += dot4(Ps[(C + c) * C4 + q], y4[q]); }
            const float g = dxn[c] * (1.f - th[c] * th[c]) + carry[c];        // dL/dh_t
            const float v = sigm(z1);
            carry[c] = fmaxf(v, amin) * g;                                    // what flows back to h_(t-1)
            const float dv = g * hp[c] - g * (z0 + cp[c]);                    // straight through the clamp, as the PyTorch path learns
            const float d0 = g * (1.f - v), d1 = dv * v * (1.f - v);
            gc[c] += d0; dz[c] = d0; dz[C + c] = d1;
        }
        if (wg) {
            #pragma unroll
            for (int q = 0; q < 2 * C4; q++) DZ[cell * 2 * C4 + q] = pack4(dz[4 * q], dz[4 * q + 1], dz[4 * q + 2], dz[4 * q + 3]);
            #pragma unroll
            for (int q = 0; q < C4; q++) YS[cell * C4 + q] = pack4(y4[q].x, y4[q].y, y4[q].z, y4[q].w);
        }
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
        PMARK(3)
        __syncthreads();
        PMARK(4)
        // weight gradients of this moment: each warp of 32 threads sums whole 4-wide blocks over the grid together (shuffle reduction)
        if (wg) for (int item = warp; item < NITEMS; item += N / 32) {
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
        PMARK(5)
        // dL/dx_l = dL/dx_(l+1) (straight-through flow) + the pipes run backwards
        float4 gx[C4];
        #pragma unroll
        for (int q = 0; q < C4; q++) gx[q] = make_float4(dxn[4 * q], dxn[4 * q + 1], dxn[4 * q + 2], dxn[4 * q + 3]);
        #pragma unroll
        STEN(gx, DY, -1)
        #pragma unroll
        for (int q = 0; q < C4; q++) {
            dx[(base + 4 * q) * N + cell] = gx[q].x; dx[(base + 4 * q + 1) * N + cell] = gx[q].y; dx[(base + 4 * q + 2) * N + cell] = gx[q].z; dx[(base + 4 * q + 3) * N + cell] = gx[q].w;
        }
        PMARK(6)
        __syncthreads();
        PMARK(7)
    }
    PFLUSH(8)
    #pragma unroll
    for (int c = 0; c < C; c++) atomicAdd(&gcell[c * N + cell], gc[c]);
    const float wsc = (float)(wst > 1 ? wst : 1);
    for (int i = cell; i < NACC; i += N) {
        const float v = ACC[i] * wsc;
        if (i < 27 * C) atomicAdd(&gDwT[i], v);
        else if (i < 27 * C + 2 * C * C) atomicAdd(&gP[i - 27 * C], v);
        else if (i < 27 * C + 2 * C * C + 2 * C) atomicAdd(&gbp[i - 27 * C - 2 * C * C], v);
        else atomicAdd(&gbd[i - 27 * C - 2 * C * C - 2 * C], v);
    }
}
'''


def shared_bytes2(C, G, back):
    N = G ** 3; C4 = C // 4
    if not back: return ((N + 1) * C4 + 27 * C4 + 2 * C * C4) * 16
    return 2 * (N + 1) * C4 * 16 + N * 3 * C4 * 8 + (27 * C4 + 2 * C * C4 + C * 2 * C4) * 16 + (27 * C + 2 * C * C + 3 * C) * 4


def load2(C, G):
    import ca_persistent as cap
    key = (C, G, "v2")
    if key in _MOD: return _MOD[key]
    torch.cuda.init(); torch.zeros(1, device="cuda")
    maj, mnr = torch.cuda.get_device_capability(); cub, log = cap.compile_cubin(f"sm_{maj}{mnr}", CUDA_SRC2.replace("__C__", str(C)).replace("__G__", str(G)))
    cu = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")
    mod = ctypes.c_void_p(); r = cu.cuModuleLoadData(ctypes.byref(mod), cub)
    if r: raise RuntimeError(f"cuModuleLoadData failed: {r}")
    fns = []
    for name, back in (("pf2_forward", False), ("pf2_backward", True)):
        f = ctypes.c_void_p(); r = cu.cuModuleGetFunction(ctypes.byref(f), mod, name.encode())
        if r: raise RuntimeError(f"cuModuleGetFunction {name}: {r}")
        r = cu.cuFuncSetAttribute(f, 8, ctypes.c_int(shared_bytes2(C, G, back)))
        if r: raise RuntimeError(f"cuFuncSetAttribute(max dynamic shared {shared_bytes2(C, G, back)}) failed: {r}")
        fns.append(f)
    _MOD[key] = (fns[0], fns[1], cu, mod)
    return _MOD[key]


def layer_fwd_cuda2(x, u, h, p, first, spont, seed, amin, G):
    Dw, bd, P, bp, cellp = p; B, T, C = x.shape[:3]; fwd, _, cu, _m = load2(C, G); Wt = Dw.t().contiguous()
    _launch(cu, fwd, B, G ** 3, shared_bytes2(C, G, False), [x, u, h, Wt, bd, P, bp, cellp, int(T), int(first), float(spont), ctypes.c_uint(seed & 0xFFFFFFFF), float(amin)])


def layer_bwd_cuda2(x, dx, h, p, g, amin, G):
    Dw, bd, P, bp, cellp = p; B, T, C = x.shape[:3]; _, bwd, cu, _m = load2(C, G); Wt = Dw.t().contiguous(); Pt = P.t().contiguous(); gDwT = torch.zeros_like(Wt)
    _launch(cu, bwd, B, G ** 3, shared_bytes2(C, G, True), [x, dx, h, Wt, bd, P, Pt, bp, cellp, gDwT, g[1], g[2], g[3], g[4], int(T), float(amin), int(WST[0])])
    g[0] += gDwT.t()


IMPL = [2]                                                     # which CUDA kernels train with: 2 = four-wide loads + warp-shuffle gradient sums, 1 = the first version
WST = [1]                                                      # weight gradients from every WST-th moment only (v2 backward; 1 = exact); the other gradients stay exact


# ------------------------------------------------------------------------------------------------ one layer, CUDA or torch twin (same layouts: [B, T, C, N])
def layer_fwd_cuda(x, u, h, p, first, spont, seed, amin, G):
    Dw, bd, P, bp, cellp = p; B, T, C = x.shape[:3]; fwd, _, cu, _m = load(C, G); cpt, nt = VARIANT[0]
    _launch(cu, fwd, B, nt, shared_bytes(C, G, False), [x, u, h, Dw, bd, P, bp, cellp, int(T), int(first), float(spont), ctypes.c_uint(seed & 0xFFFFFFFF), float(amin)])


def layer_bwd_cuda(x, dx, h, p, g, amin, G):
    Dw, bd, P, bp, cellp = p; B, T, C = x.shape[:3]; _, bwd, cu, _m = load(C, G); cpt, nt = VARIANT[0]
    _launch(cu, bwd, B, nt, shared_bytes(C, G, True), [x, dx, h, Dw, bd, P, bp, cellp, g[0], g[1], g[2], g[3], g[4], int(T), float(amin)])


def _gates(xl, p, G):                                                      # xl (B, C, G, G, G) -> depthwise y, z
    Dw, bd, P, bp, cellp = p; C = xl.shape[1]
    y = F.conv3d(xl, Dw.view(C, 1, 3, 3, 3), bd, padding=1, groups=C)
    z = F.conv3d(y, P.view(2 * C, C, 1, 1, 1), bp)
    return y, z


def layer_fwd_torch(x, u, h, p, first, spont, seed, amin, G):
    B, T, C, N = x.shape; hv = x.new_zeros(B, C, G, G, G); cellp = p[4].view(1, C, G, G, G)
    if first and spont > 0: gen = torch.Generator(device=x.device).manual_seed(seed & 0x7FFFFFFF)
    for t in range(T):
        if first:
            xl = x.new_zeros(B, C, G, G, G); xl[:, :, 0] = u[:, t]
            if spont > 0: xl = xl + spont * (torch.rand(xl.shape, generator=gen, device=x.device) < 0.01).float() * torch.randn(xl.shape, generator=gen, device=x.device)
        else: xl = x[:, t].view(B, C, G, G, G).clone()
        _, z = _gates(xl, p, G); v = torch.sigmoid(z[:, C:])
        hv = v.clamp(min=amin) * hv + (1 - v) * (z[:, :C] + cellp)
        h[:, t] = hv.reshape(B, C, N); x[:, t] = (xl + torch.tanh(hv)).reshape(B, C, N)


def layer_bwd_torch(x, dx, h, p, g, amin, G):
    B, T, C, N = x.shape; Dw = p[0].view(C, 1, 3, 3, 3); P = p[2].view(2 * C, C, 1, 1, 1); cellp = p[4].view(1, C, G, G, G)
    gDw, gbd, gP, gbp, gcell = g; carry = x.new_zeros(B, C, G, G, G)
    for t in range(T - 1, -1, -1):
        ht = h[:, t].view(B, C, G, G, G); hp = h[:, t - 1].view(B, C, G, G, G) if t > 0 else torch.zeros_like(ht)
        xl = x[:, t].view(B, C, G, G, G) - torch.tanh(ht); x[:, t] = xl.reshape(B, C, N)
        y, z = _gates(xl, p, G); v = torch.sigmoid(z[:, C:]); dxn = dx[:, t].view(B, C, G, G, G).clone()
        gh = dxn * (1 - torch.tanh(ht) ** 2) + carry; carry = v.clamp(min=amin) * gh
        dv = gh * hp - gh * (z[:, :C] + cellp)                        # straight through the clamp, as LinScan does
        dz = torch.cat([gh * (1 - v), dv * v * (1 - v)], 1)
        gcell += dz[:, :C].sum(0).reshape(C, N)
        dy = F.conv_transpose3d(dz, P)
        gP += (dz.transpose(0, 1).reshape(2 * C, -1) @ y.transpose(0, 1).reshape(C, -1).T).reshape_as(gP)
        gbp += dz.sum((0, 2, 3, 4)); gbd += dy.sum((0, 2, 3, 4))
        gDw += torch.nn.grad.conv3d_weight(xl, Dw.shape, dy, padding=1, groups=C).reshape_as(gDw)
        dx[:, t] = (dxn + F.conv_transpose3d(dy, Dw, padding=1, groups=C)).reshape(B, C, N)


# ------------------------------------------------------------------------------------------------ reused work buffers (a new batch length every step
class _Scratch:                                                     # would otherwise fragment a 6 GB card until Windows starts paging GPU memory)
    def __init__(self): self.flat, self.cap, self.busy = [], 0, False
    def take(self, L, B, T, C, N, like):
        """L + 2 buffers shaped (B, T, C, N): layer output x, one h per layer, dx; None if the buffers are still waiting for a backward"""
        if self.busy: return None
        need = B * T * C * N
        if need > self.cap or len(self.flat) != L + 2 or self.flat[0].device != like.device or self.flat[0].dtype != like.dtype:
            self.flat = []; self.cap = B * ((T + 127) // 64 * 64) * C * N          # a bit of headroom, so a longer batch rarely re-allocates
            self.flat = [like.new_empty(self.cap) for _ in range(L + 2)]
        self.busy = True
        return [f[:need].view(B, T, C, N) for f in self.flat]


SCRATCH = _Scratch()


def _fns(backend, impl=None):
    """(forward, backward) layer functions for a backend / kernel version"""
    if backend != "cuda": return layer_fwd_torch, layer_bwd_torch
    impl = IMPL[0] if impl is None else impl
    if impl == 3:
        import pipes_fast3 as p3; return p3.layer_fwd_cuda3, p3.layer_bwd_cuda3
    return (layer_fwd_cuda2, layer_bwd_cuda2) if impl == 2 else (layer_fwd_cuda, layer_bwd_cuda)


# ------------------------------------------------------------------------------------------------ the whole stack as one autograd function
class PipesCore(torch.autograd.Function):
    """u: ear output on face z=0, (B, T, C, G, G); params: 5 per layer (Dw (C,27), bd (C,), P (2C,C), bp (2C,), cell (C,N))
    -> feats = tanh(mean over depth of the top layer) (B, T, C*G*G), hear = tanh(face y=0 after layer L//2) (B, T, C*G*G)"""
    @staticmethod
    def forward(ctx, u, G, spont, amin, backend, seed, keep, hear_at, *params):
        cast = (lambda q: q.detach().float().contiguous()) if backend == "cuda" else (lambda q: q.detach().contiguous())
        u = cast(u); B, T, C = u.shape[:3]; N = G ** 3; L = len(params) // 5
        ps = [[cast(q) for q in params[5 * l:5 * l + 5]] for l in range(L)]
        if backend == "cuda" and IMPL[0] in (4, 5, 6, 7, 8):                                # the same kernels run in time chunks (pipes_fast4.py): the layer-to-layer data stays in the L2 cache
            import pipes_fast4 as p4, sys as _sys
            gt = _sys.modules.get("gru_fast"); ev = gt._ev_start() if gt is not None else None                    # --gru_timing: CUDA events around the whole stack (forward)
            r = p4.core_forward(ctx, u, G, spont, amin, seed, keep, hear_at, ps, B, T, C, N, L)
            if gt is not None: gt._ev_end("pipes_fwd", ev)
            return r
        run = _fns(backend)[0]
        buf = SCRATCH.take(L, B, T, C, N, u); pooled = buf is not None
        if not pooled: buf = [u.new_empty(B, T, C, N) for _ in range(L + 2)]
        x = buf[0]; hs = []; hear = None
        for l in range(L):
            h = buf[1 + l]; run(x, u, h, ps[l], l == 0, spont if l == 0 else 0.0, seed, amin, G); hs.append(h)
            if l == hear_at: hear = torch.tanh(x.view(B, T, C, G, G, G)[:, :, :, :, 0]).reshape(B, T, C * G * G)
        feats = torch.tanh(x.view(B, T, C, G, G, G).mean(3)).reshape(B, T, C * G * G)
        ctx.x, ctx.hs, ctx.ps, ctx.G, ctx.amin, ctx.backend, ctx.dx, ctx.pooled = x, hs, ps, G, amin, backend, buf[L + 1], pooled
        ctx.hear_at = hear_at; ctx.save_for_backward(feats, hear)
        if not keep:                                                          # nobody will ask for gradients: hand the buffers straight back
            if pooled: SCRATCH.busy = False
            ctx.x = ctx.hs = ctx.dx = None
        return feats, hear

    @staticmethod
    def backward(ctx, dfeats, dhear):
        if getattr(ctx, "impl4", False):
            import pipes_fast4 as p4, sys as _sys
            gt = _sys.modules.get("gru_fast"); ev = gt._ev_start() if gt is not None else None
            r = p4.core_backward(ctx, dfeats, dhear)
            if gt is not None: gt._ev_end("pipes_bwd", ev)
            return r
        feats, hear = ctx.saved_tensors; x, hs, ps, G, amin = ctx.x, ctx.hs, ctx.ps, ctx.G, ctx.amin
        B, T, C, N = x.shape; L = len(ps); run = _fns(ctx.backend)[1]
        dtop = (dfeats.to(x.dtype) * (1 - feats * feats) / G).view(B, T, C, 1, G, G)
        dx = ctx.dx; dx.view(B, T, C, G, G, G).copy_(dtop.expand(B, T, C, G, G, G))
        grads = []
        for l in range(L - 1, -1, -1):
            if l == ctx.hear_at: dx.view(B, T, C, G, G, G)[:, :, :, :, 0] += (dhear.to(x.dtype) * (1 - hear * hear)).view(B, T, C, G, G)
            g = [torch.zeros_like(ps[l][0]), torch.zeros_like(ps[l][1]), torch.zeros_like(ps[l][2]), torch.zeros_like(ps[l][3]), torch.zeros_like(ps[l][4])]
            run(x, dx, hs[l], ps[l], g, amin, G); hs[l] = None
            grads.append(g)
        du = dx.view(B, T, C, G, G, G)[:, :, :, 0].clone()
        if ctx.pooled: SCRATCH.busy = False
        ctx.x = ctx.hs = ctx.ps = ctx.dx = None
        flat = [q for g in grads[::-1] for q in g]
        return (du, None, None, None, None, None, None, None) + tuple(flat)


def supported(m):
    """can this StreamPipe run on the fast core?"""
    if m.mouth_kind != "mean" or m.eye is not None or any(r != 1 for r in m.rates) or m.C > 12 or m.C % 4 or m.G ** 3 != 512: return False
    if torch.cuda.is_available() and next(m.parameters()).is_cuda and torch.cuda.get_device_capability() < (8, 0): return False   # needs ~90 KB shared memory per block (not on a T4)
    for lay in m.layers:
        s = lay.pipes
        if not (isinstance(s, nn.Sequential) and isinstance(s[0], nn.Conv3d) and s[0].groups == m.C and s[0].kernel_size == (3, 3, 3)): return False
    return True


def layer_params(m):
    out = []
    for lay in m.layers:
        first, pw = lay.pipes[0], lay.pipes[1]; C = m.C
        out += [first.weight.reshape(C, 27), first.bias, pw.weight.reshape(2 * C, C), pw.bias, lay.cell.reshape(C, -1)]
    return out


def run_core(m, mel, fb, backend=None, amin=0.05, seed=None):
    """the fast replacement for the chunked loop of StreamPipe.forward -> (feats, hear)"""
    B, T = mel.shape[:2]; C, G = m.C, m.G
    u = m.ear(torch.cat([mel, m.emb(fb)], -1)).view(B, T, C, G, G)
    backend = backend or getattr(m, "fast_backend", None) or ("cuda" if mel.is_cuda else "torch")
    if seed is None: seed = int(torch.randint(0, 2 ** 31 - 1, (1,)).item()) if m.spont > 0 else 0
    with torch.autocast(device_type=mel.device.type, enabled=False):
        conv = (lambda q: q.float()) if backend == "cuda" else (lambda q: q)
        u, ps = conv(u), [conv(q) for q in layer_params(m)]
        keep = torch.is_grad_enabled() and (u.requires_grad or any(q.requires_grad for q in ps))       # a FROZEN core gets no backward: keep nothing for one
        return PipesCore.apply(u, G, float(m.spont), float(amin), backend, seed, keep, int(m.hear_at), *ps)


# ------------------------------------------------------------------------------------------------ self test
def _compare(ref, fast, mel, fb, tgt, names=None):
    out = {}
    for m in (ref, fast): m.zero_grad(); m.train()
    def loss(m):
        o = m(mel, fb); l = F.cross_entropy(o[0].float().reshape(-1, 257), tgt.reshape(-1)) + 0.5 * F.cross_entropy(o[1].float().reshape(-1, 257), tgt.reshape(-1))
        if len(o) > 2: l = l + sum(0.1 * v.float().logsumexp(-1).mean() for v in o[2:])
        return l
    l1 = loss(ref); l1.backward(); l2 = loss(fast); l2.backward()
    pr, pf = dict(ref.named_parameters()), dict(fast.named_parameters())
    worst = {}
    for n in pr:
        if pr[n].grad is None: continue
        d = float((pr[n].grad - pf[n].grad).abs().max() / pr[n].grad.abs().max().clamp(min=1e-12))
        key = n.split(".")[0] + ("." + n.split(".")[2] + "." + n.split(".")[3] if n.startswith("layers.") and n.count(".") >= 3 else "." + n.split(".")[-1])
        if n.startswith("layers."): key = "layers." + ".".join(n.split(".")[2:])
        worst[key] = max(worst.get(key, 0.0), d)
    return float(l1), float(l2), worst


def selftest(path=None, device="cuda"):
    """python stream.py pfast : compile, compare with ordinary autograd (fp32), then time a real training step both ways"""
    import copy, traceback, stream
    try:
        torch.manual_seed(0); dev = device
        if path and os.path.isfile(path):
            ck = torch.load(path, map_location="cpu"); cfg = dict(ck["cfg"], spont=0.0); sd = ck["model"]
        else: cfg = dict(core="pipe", motor=256, stride=2, ca_g=8, ca_c=12, pipe_l=6, ca_k=3, spont=0.0, pipe_chunk=32, pipe_sep=True, pipe_scan="cumprod", pipe_mouth="mean", pipe_aux=423, pipe_kind=25); sd = None
        ref = stream.build(cfg)
        if sd is not None: ref.load_state_dict(sd)
        ref = ref.to(dev); ref.ckpt = False
        fast = copy.deepcopy(ref); fast.fast_core = True
        print("device", torch.cuda.get_device_name(0) if dev == "cuda" else "cpu", "| model", path or "random", "| supported", supported(fast), flush=True)
        if dev == "cuda":
            torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
            v = ctypes.c_int()
            try:
                f, b, cu, _ = load2(cfg["ca_c"], cfg["ca_g"])
                print("v2 kernels: " + " | ".join(nm + ": " + ", ".join(f"{lab} {(cu.cuFuncGetAttribute(ctypes.byref(v), attr, h), v.value)[1]}" for attr, lab in ((4, "regs"), (3, "spill B"))) for nm, h in (("fwd", f), ("bwd", b))), flush=True)
            except Exception as e: print("v2 kernels: FAILED", str(e)[:300], flush=True)
            try:
                import pipes_fast3 as p3
                f, b, cu, _ = p3.load3(cfg["ca_c"], cfg["ca_g"])
                print("v3 kernels: " + " | ".join(nm + ": " + ", ".join(f"{lab} {(cu.cuFuncGetAttribute(ctypes.byref(v), attr, h), v.value)[1]}" for attr, lab in ((4, "regs"), (3, "spill B"))) for nm, h in (("fwd", f), ("bwd", b))), flush=True)
            except Exception as e: print("v3 kernels: FAILED", str(e)[:400], flush=True)
            try:
                import pipes_fast3 as p3; p3.compare()
            except Exception as e: print("v3 vs v2: FAILED", str(e)[:400], flush=True)
            for var in VARIANTS[:1]:
                try:
                    f, b, cu, _ = load(cfg["ca_c"], cfg["ca_g"], var)
                    info = " | ".join(nm + ": " + ", ".join(f"{lab} {(cu.cuFuncGetAttribute(ctypes.byref(v), attr, h), v.value)[1]}" for attr, lab in ((4, "regs"), (3, "spill B"))) for nm, h in (("fwd", f), ("bwd", b)))
                    print(f"variant (cells/thread, threads) = {var}: {info}", flush=True)
                except Exception as e: print(f"variant {var}: FAILED {str(e)[:300]}", flush=True)
        for T, B in ((24, 2), (96, 3)):
            mel = torch.randn(B, T, 40, device=dev); fb = torch.randint(0, 258, (B, T), device=dev); tgt = torch.randint(0, 257, (B, T), device=dev)
            for impl in ((3, 2, 1) if dev == "cuda" else (1,)):
                IMPL[0] = impl
                l1, l2, worst = _compare(ref, fast, mel, fb, tgt)
                print(f"T={T} kernels v{impl}: loss autograd {l1:.6f} fast {l2:.6f} (diff {abs(l1 - l2):.1e}) | worst relative gradient differences: " + ", ".join(f"{k} {v_:.1e}" for k, v_ in sorted(worst.items(), key=lambda kv: -kv[1])[:6]), flush=True)
            IMPL[0] = 2
        if dev != "cuda": return
        torch.backends.cudnn.allow_tf32 = True; torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.benchmark = True
        B, T = 16, 640; mel = torch.randn(B, T, 40, device=dev); fb = torch.randint(0, 258, (B, T), device=dev); tgt = torch.randint(0, 257, (B, T), device=dev)
        ref.spont = fast.spont = 0.03
        def timed(m, label, n=4):
            m.train()
            for i in range(n + 1):
                if i == 1: torch.cuda.synchronize(); t0 = time.time(); torch.cuda.reset_peak_memory_stats()
                m.zero_grad()
                with torch.autocast("cuda", dtype=torch.bfloat16): o = m(mel, fb)
                (F.cross_entropy(o[0].float().reshape(-1, 257), tgt.reshape(-1)) + F.cross_entropy(o[1].float().reshape(-1, 257), tgt.reshape(-1))).backward()
            torch.cuda.synchronize(); dt = (time.time() - t0) / n
            print(f"  {label}: {dt * 1000:.0f} ms per forward+backward (batch {B}, {T} moments), peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.2f} GB", flush=True); return dt
        ref.ckpt = True; a = timed(ref, "PyTorch path (checkpointed)")
        best = None
        for impl in (3, 2, 1):
            IMPL[0] = impl
            try:
                b_ = timed(fast, f"fast core v{impl}")
                if best is None or b_ < best[0]: best = (b_, impl)
            except Exception as e: print(f"  fast core v{impl}: FAILED {str(e)[:300]}", flush=True)
        IMPL[0] = best[1]
        print(f"FAST CORE SPEEDUP: {a / best[0]:.1f}x (best: kernels v{best[1]})", flush=True)
        # where the time goes inside the fast core
        x = torch.zeros(B, T, cfg["ca_c"], cfg["ca_g"] ** 3, device=dev); h = torch.empty_like(x); u = torch.randn(B, T, cfg["ca_c"], cfg["ca_g"], cfg["ca_g"], device=dev)
        ps = [q.detach().float().contiguous() for q in layer_params(fast)[:5]]
        dxr = torch.randn_like(x) * 1e-3
        for impl in (3, 2):
            fw, bw = _fns("cuda", impl)
            for name, fn in ((f"v{impl} forward kernel, layer 0", lambda: fw(x, u, h, ps, True, 0.03, 1, 0.05, cfg["ca_g"])), (f"v{impl} forward kernel, other layer", lambda: fw(x, u, h, ps, False, 0.0, 1, 0.05, cfg["ca_g"])),
                             (f"v{impl} backward kernel", lambda: bw(x, dxr, h, ps, [torch.zeros_like(q) for q in ps], 0.05, cfg["ca_g"]))):
                fn(); torch.cuda.synchronize(); t0 = time.time()
                for _ in range(3): fn()
                torch.cuda.synchronize(); print(f"  {name}: {(time.time() - t0) / 3 * 1000:.1f} ms", flush=True)
        try:
            import pipes_fast3 as p3; print("backward kernel (v3) with parts switched off:", flush=True); p3.ablate()
        except Exception as e: print("ablation FAILED", str(e)[:400], flush=True)
    except Exception:
        traceback.print_exc(); print("PFAST FAILED", flush=True)


def selftest_wst(path="out/motor256b.pt", data="data_p16r.pt", device="cuda"):
    """python stream.py pwst [model] [data] : pipes weight gradients from every Nth moment only (WST).  Real batches, the real model:
    how long one forward+backward takes, and how close the gradients stay to the exact ones (relative error, cosine) - the core's weights and everything else"""
    import stream, math
    torch.manual_seed(0); dev = device
    ck = torch.load(path, map_location="cpu"); cfg = dict(ck["cfg"], spont=0.03)
    m = stream.build(cfg); m.load_state_dict(ck["model"]); m = m.to(dev); m.fast_core = True; m.ckpt = False; m.train()
    stream.STRIDE = 2; stream.S = 2; stream.LATENCY = 12; stream.GAP_SCALE = 1.0
    items, st = stream.load_items(data, ["v0"], 2); sil = ((st["floor"] - st["mean"]) / st["std"])[None]
    torch.backends.cudnn.allow_tf32 = True; torch.backends.cuda.matmul.allow_tf32 = True
    IMPL[0] = 2; ok_pr = []
    def run(wst, B, k=3, seed=5, reps=1):
        WST[0] = wst; random_state = torch.get_rng_state()
        import random as _r; _r.seed(seed); torch.manual_seed(seed)
        M, FB, TG, wins = stream.batch(items, sil, B, k, 0.0)
        n = (-M.shape[1]) % 32
        if n: M = torch.cat([M, sil[None].expand(B, n, -1)], 1); FB = torch.cat([FB, torch.full((B, n), stream.NONE, dtype=FB.dtype)], 1); TG = torch.cat([TG, torch.full((B, n), -100, dtype=TG.dtype)], 1)
        M, FB, TG = M.to(dev), FB.to(dev), TG.to(dev)
        out = None
        for r in range(reps + 1):
            if r == 1: torch.cuda.synchronize(); t0 = time.time()
            m.zero_grad(); torch.manual_seed(seed + 1)
            with torch.autocast("cuda", dtype=torch.bfloat16): o = m(M, FB)
            loss = F.cross_entropy(o[0].float().reshape(-1, 257), TG.reshape(-1), ignore_index=-100)
            loss.backward()
            if r == 0: out = {n_: p.grad.detach().clone().float() for n_, p in m.named_parameters() if p.grad is not None}
        torch.cuda.synchronize(); dt = (time.time() - t0) / reps if reps else 0.0
        return out, dt, float(loss), M.shape
    print("device", torch.cuda.get_device_name(0), "| model", path, "| data", data, flush=True)
    res = {}
    for B in (16, 20):
        for wst in (1, 2, 4, 8):
            try: res[(B, wst)] = run(wst, B, reps=3)
            except Exception as e: print(f"  B={B} wst={wst}: FAILED {str(e)[:300]}", flush=True); continue
            g, dt, loss, shp = res[(B, wst)]
            line = f"B={B:2d} wgrad stride {wst}: {dt * 1000:6.0f} ms per forward+backward (moments {shp[1]}), loss {loss:.4f}"
            if wst > 1 and (B, 1) in res:
                g1 = res[(B, 1)][0]
                for lab, sel in (("pipes layers", lambda n: n.startswith("layers.")), ("everything else", lambda n: not n.startswith("layers."))):
                    a_ = torch.cat([g1[n].flatten() for n in g1 if sel(n)]); b_ = torch.cat([g[n].flatten() for n in g1 if sel(n)])
                    rel = float((a_ - b_).norm() / a_.norm().clamp(min=1e-12)); cos = float((a_ * b_).sum() / (a_.norm() * b_.norm()).clamp(min=1e-12))
                    line += f" | {lab}: rel.err {rel:.3f} cos {cos:.4f}"
            print(line, flush=True)
    # same batch, same stride, a different phase (seed): how much do the exact gradients of two independent batches differ from each other? (the noise a stride has to be small against)
    try:
        ga = run(1, 16, seed=11)[0]; gb = run(1, 16, seed=12)[0]
        a_ = torch.cat([ga[n].flatten() for n in ga if n.startswith("layers.")]); b_ = torch.cat([gb[n].flatten() for n in ga if n.startswith("layers.")])
        print(f"reference: two DIFFERENT exact batches of 16: pipes-layer gradient cosine {float((a_ * b_).sum() / (a_.norm() * b_.norm())):.4f}, rel.diff {float((a_ - b_).norm() / a_.norm()):.3f}", flush=True)
    except Exception as e: print("reference batches FAILED", str(e)[:300], flush=True)
    WST[0] = 1
    print(f"GPU memory peak allocated {torch.cuda.max_memory_allocated() / 1e9:.2f} GB, reserved {torch.cuda.memory_reserved() / 1e9:.2f} GB", flush=True)


def selftest_gg(path="out/motor256b.pt", data="data_p16r.pt", device="cuda", T=512, B=20):
    """python stream.py pgg : the speech-area GRU as CUDA graphs against the ordinary GRU on a real batch (same noise): loss and EVERY gradient, 3 calls (capture, replay, replay)"""
    import stream
    torch.manual_seed(0); dev = device
    ck = torch.load(path, map_location="cpu"); cfg = dict(ck["cfg"], spont=0.03)
    m = stream.build(cfg); m.load_state_dict(ck["model"]); m = m.to(dev); m.fast_core = True; m.ckpt = False; m.train(); IMPL[0] = 2; WST[0] = 1
    stream.STRIDE = 2; stream.S = 2; stream.LATENCY = 12; stream.GAP_SCALE = 1.0; stream.TCAP = T
    items, st = stream.load_items(data, ["v0"], 2); sil = ((st["floor"] - st["mean"]) / st["std"])[None]
    import random as _r; _r.seed(3); torch.manual_seed(3)
    M, FB, TG, wins = stream.batch(items, sil, B, 3, 0.0); M, FB, TG = M.to(dev), FB.to(dev), TG.to(dev)
    torch.backends.cudnn.allow_tf32 = True; torch.backends.cuda.matmul.allow_tf32 = True
    def run(graph):
        m.gru_graph = graph; m.zero_grad(); torch.manual_seed(7)
        with torch.autocast("cuda", dtype=torch.float16): o = m(M, FB)
        loss = F.cross_entropy(o[0].float().reshape(-1, 257), TG.reshape(-1), ignore_index=-100); loss.backward(); torch.cuda.synchronize()
        return float(loss.detach()), {n: p.grad.detach().clone().float() for n, p in m.named_parameters() if p.grad is not None}
    le, ge = run(False)
    for call in range(3):
        lg, gg = run(True)
        worst = max(((ge[n] - gg[n]).norm() / ge[n].norm().clamp(min=1e-12)).item() for n in ge); wn = max(ge, key=lambda n: ((ge[n] - gg[n]).norm() / ge[n].norm().clamp(min=1e-12)).item())
        print(f"graph call {call}: loss {lg:.5f} (eager {le:.5f}) | worst relative gradient error {worst:.2e} ({wn})", flush=True)
    print("GRAPH CORRECT" if worst < 2e-2 else "GRAPH DIFFERS", flush=True)
    for graph in (False, True):
        m.gru_graph = graph
        for r in range(6):
            if r == 2: torch.cuda.synchronize(); t0 = time.time()
            m.zero_grad()
            with torch.autocast("cuda", dtype=torch.float16): o = m(M, FB)
            F.cross_entropy(o[0].float().reshape(-1, 257), TG.reshape(-1), ignore_index=-100).backward()
        torch.cuda.synchronize(); print(f"  {'graphed' if graph else 'eager  '} GRU: {(time.time() - t0) / 4 * 1000:.0f} ms per forward+backward (B {B}, T {T})", flush=True)



def profile_v2(B=20, T=512, wst=4, G=8, C=12):
    """python stream.py pprof : cycles per moment spent in each phase of the production kernels (v2), thread 0 of block 0 (clock64), at the training shape"""
    import ca_persistent as cap
    torch.cuda.init(); torch.zeros(1, device="cuda"); N = G ** 3; dev = "cuda"
    maj, mnr = torch.cuda.get_device_capability()
    cub, log = cap.compile_cubin(f"sm_{maj}{mnr}", "#define PROF 1\n" + CUDA_SRC2.replace("__C__", str(C)).replace("__G__", str(G)))
    cu = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")
    mod = ctypes.c_void_p(); r = cu.cuModuleLoadData(ctypes.byref(mod), cub)
    if r: raise RuntimeError(f"cuModuleLoadData failed: {r}")
    fns = []
    for name, back in (("pf2_forward", False), ("pf2_backward", True)):
        f = ctypes.c_void_p(); r = cu.cuModuleGetFunction(ctypes.byref(f), mod, name.encode())
        if r: raise RuntimeError(f"cuModuleGetFunction {name}: {r}")
        r = cu.cuFuncSetAttribute(f, 8, ctypes.c_int(shared_bytes2(C, G, back) + 128))
        if r: raise RuntimeError(f"cuFuncSetAttribute failed: {r}")
        fns.append(f)
    dptr = ctypes.c_uint64(); sz = ctypes.c_size_t()
    r = cu.cuModuleGetGlobal_v2(ctypes.byref(dptr), ctypes.byref(sz), mod, ctypes.c_char_p(b"g_prof"))
    if r: raise RuntimeError(f"cuModuleGetGlobal failed: {r}")
    def read_prof():
        torch.cuda.synchronize(); buf = (ctypes.c_longlong * 32)()
        r = cu.cuMemcpyDtoH_v2(ctypes.c_void_p(ctypes.addressof(buf)), dptr, ctypes.c_size_t(32 * 8))
        if r: raise RuntimeError(f"cuMemcpyDtoH failed: {r}")
        return list(buf)
    torch.manual_seed(0)
    x = torch.randn(B, T, C, N, device=dev) * 0.3; dx = torch.randn(B, T, C, N, device=dev) * 0.1; h = torch.randn(B, T, C, N, device=dev) * 0.3; u = torch.zeros(B, T, C, G, G, device=dev)
    Dw = torch.randn(C, 27, device=dev) * 0.1; bd = torch.zeros(C, device=dev); P = torch.randn(2 * C, C, device=dev) * 0.2; bp = torch.zeros(2 * C, device=dev); cellp = torch.zeros(C, N, device=dev)
    Wt = Dw.t().contiguous(); Pt = P.t().contiguous(); gDwT = torch.zeros_like(Wt); g1 = torch.zeros(C, device=dev); g2 = torch.zeros(2 * C, C, device=dev); g3 = torch.zeros(2 * C, device=dev); g4 = torch.zeros(C, N, device=dev)
    fwd = lambda: _launch(cu, fns[0], B, N, shared_bytes2(C, G, False), [x, u, h, Wt, bd, P, bp, cellp, int(T), 0, 0.0, ctypes.c_uint(1), 0.05])
    bwd = lambda: _launch(cu, fns[1], B, N, shared_bytes2(C, G, True), [x, dx, h, Wt, bd, P, Pt, bp, cellp, gDwT, g1, g2, g3, g4, int(T), 0.05, int(wst)])
    print(f"device {torch.cuda.get_device_name(0)} | B={B} T={T} wst={wst} | SM clock reported {torch.cuda.get_device_properties(0).multi_processor_count} SMs", flush=True)
    for name, fn, off, labels in (("FORWARD", fwd, 0, ["global loads + Xs store", "barrier 1", "stencil (27 taps)", "pointwise + gating + global stores", "barrier 2"]),
                                  ("BACKWARD", bwd, 8, ["global loads + rebuild + Xs store", "barrier 1", "recompute stencil", "pointwise, gating, dz, dy, DZ/YS/DY stores", "barrier 2", "weight-gradient items", "transposed stencil + dx stores", "barrier 3"])):
        for _ in range(2): fn()
        torch.cuda.synchronize(); e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True); e0.record(); fn(); e1.record(); torch.cuda.synchronize(); ms = e0.elapsed_time(e1)
        pr = read_prof(); cyc = pr[off:off + len(labels)]; tot = sum(cyc) / T
        print(f"{name}: {ms:.2f} ms for {T} moments = {ms / T * 1000:.1f} us per moment | thread 0 of block 0: {tot:.0f} cycles per moment (implied clock {tot * T / (ms * 1e-3) / 1e9:.2f} GHz)", flush=True)
        for lab, c in zip(labels, cyc): print(f"    {lab:46s} {c / T:8.0f} cycles per moment  {100 * c / max(sum(cyc), 1):5.1f}%", flush=True)
