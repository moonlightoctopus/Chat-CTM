"""PIPES KERNELS v4 = the production kernels (v2) run in TIME CHUNKS.

v2 runs layer 0 over all T moments, then layer 1 over all T moments, ... : the layer-to-layer activations (251 MB per layer at the training shape, read AND written every layer) go through DRAM six times.
v4 runs layer 0..5 over moments [0, D), then layer 0..5 over [D, 2D), ... : the chunk's activations stay in the GPU's L2 cache between the layers, only h (kept for the backward) and the final output reach DRAM.
The arithmetic of every thread is identical (forward: bit-identical results), the kernels only get a moment range [t0, t1) and, in the backward, the carry between chunks goes through a small buffer.
Extras that remove more DRAM traffic: the forward kernel of the hearing layer writes tanh(face y=0) itself ('hear'), the backward kernel of the top layer reads the gradient of the output from the (B,T,C,G,G) tensor instead
of a z-expanded copy ('dtop'), and the backward kernel of the hearing layer adds the hearing gradient itself ('dhear').   FASTMATH (off): tanh.approx / ex2.approx / rcp.approx.

python stream.py pv4 : on the GPU, v4 against v2 (numbers) and timed at the training shape, for several chunk sizes.   --fast_impl 4 --pchunk D in stream.py trains with it."""
import ctypes, os, sys, time
import torch
import torch.nn.functional as F
import pipes_fast as pf

CUDA_SRC4 = r'''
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
#if defined(FASTTANH)
__device__ __forceinline__ float tnh(float x){ float r; asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }                  // hardware tanh: relative error 2^-11
#elif defined(FASTMATH) || defined(FASTTH)
__device__ __forceinline__ float tnh(float x){ return 1.0f - __fdividef(2.0f, 1.0f + __expf(2.0f * x)); }                               // 1 - 2/(e^2x + 1): absolute error ~1e-7, saturates to +-1
#else
__device__ __forceinline__ float tnh(float x){ return tanhf(x); }
#endif
#if defined(FASTMATH) || defined(FASTSIG)
__device__ __forceinline__ float sigm(float z){ return __fdividef(1.0f, 1.0f + __expf(-z)); }
#else
__device__ __forceinline__ float sigm(float z){ return 1.0f / (1.0f + expf(-z)); }
#endif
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

// moments [t0, t1) of one layer of every stream (one block per stream); the state of moment t0-1 is read back from h (L2 hit when the previous chunk just wrote it)
extern "C" __global__ void __launch_bounds__(N, 1)
pf4_forward(float* __restrict__ x, const float* __restrict__ u, float* __restrict__ h, const float4* __restrict__ Wt, const float* __restrict__ bd,
            const float4* __restrict__ P4, const float* __restrict__ bp, const float* __restrict__ cellp, float* __restrict__ hear,
            int T, int t0, int t1, int first, float spont, unsigned int seed, float amin)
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
    for (int c = 0; c < C; c++) { hv[c] = (t0 > 0) ? h[(((size_t)b * T + (t0 - 1)) * C + c) * N + cell] : 0.f; cp[c] = cellp[c * N + cell]; bdv[c] = bd[c]; bp0[c] = bp[c]; bp1[c] = bp[C + c]; }
    __syncthreads();
    for (int t = t0; t < t1; t++) {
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
            const float xn = xv[c] + tnh(hn);
            h[idx] = hn; x[idx] = xn;
            if (hear != nullptr && yc == 0) hear[(base + c) * (G * G) + zc * G + xc] = tnh(xn);        // what the hearing head listens to: the face y=0 of this layer's output
        }
        PMARK(3)
        __syncthreads();
        PMARK(4)
    }
    PFLUSH(0)
}

// moments (t0, t1] backwards of one layer; dtop (top layer): dL/d(output) as (B,T,C,G,G), the same for every z; dhear (hearing layer): extra dL/d(output) on the face y=0, (B,T,C,G,G)
extern "C" __global__ void __launch_bounds__(N, 1)
pf4_backward(float* __restrict__ x, float* __restrict__ dx, const float* __restrict__ h, const float4* __restrict__ Wt, const float* __restrict__ bd,
             const float4* __restrict__ P4, const float4* __restrict__ Pt4, const float* __restrict__ bp, const float* __restrict__ cellp,
             const float* __restrict__ dtop, const float* __restrict__ dhear, float* __restrict__ carry_io,
             float* gDwT, float* gbd, float* gP, float* gbp, float* gcell, int T, int t0, int t1, float amin, int wst)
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
    const int zc = cell / (G * G), yc = (cell / G) % G, xc = cell % G;
    PINIT
    float cp[C], carry[C], gc[C], bdv[C], bp0[C], bp1[C];
    #pragma unroll
    for (int c = 0; c < C; c++) { carry[c] = (t1 < T) ? carry_io[((size_t)b * C + c) * N + cell] : 0.f; gc[c] = 0.f; cp[c] = cellp[c * N + cell]; bdv[c] = bd[c]; bp0[c] = bp[c]; bp1[c] = bp[C + c]; }
    __syncthreads();
    for (int t = t1 - 1; t >= t0; t--) {
        const size_t base = ((size_t)b * T + t) * C;
        const bool wg = (wst <= 1) || (((t + b) % wst) == 0);               // weight gradients only from every wst-th moment (each stream its own phase), scaled up at the end
        float th[C], hp[C], dxn[C], xl[C];
        #pragma unroll
        for (int c = 0; c < C; c++) {
            const size_t idx = (base + c) * N + cell;
            const float hh = h[idx]; hp[c] = (t > 0) ? h[idx - (size_t)C * N] : 0.f;
            float dv0 = (dtop != nullptr) ? dtop[(base + c) * (G * G) + yc * G + xc] : dx[idx];
            if (dhear != nullptr && yc == 0) dv0 += dhear[(base + c) * (G * G) + zc * G + xc];
            dxn[c] = dv0;
            th[c] = tnh(hh); xl[c] = x[idx] - th[c]; x[idx] = xl[c];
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
    if (t0 > 0) {                                                     // what flows back to h_(t0-1): the next chunk of this layer starts from it
        #pragma unroll
        for (int c = 0; c < C; c++) carry_io[((size_t)b * C + c) * N + cell] = carry[c];
    }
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

# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# v5 = v4 + the layer's weights as a kernel PARAMETER (constant bank): every stencil / pointwise FFMA takes its weight straight from there -> no shared-memory loads of weights (they were half of all LDS.128),
# no registers for the 36 biases, no shared-memory copy of the weights at kernel start.  The host passes the 648 floats of a layer by value (one device->host copy per forward for all layers).
CUDA_SRC5 = r'''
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
#if defined(FASTTANH)
__device__ __forceinline__ float tnh(float x){ float r; asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }                  // hardware tanh: relative error 2^-11
#elif defined(FASTMATH) || defined(FASTTH)
__device__ __forceinline__ float tnh(float x){ return 1.0f - __fdividef(2.0f, 1.0f + __expf(2.0f * x)); }                               // 1 - 2/(e^2x + 1): absolute error ~1e-7, saturates to +-1
#else
__device__ __forceinline__ float tnh(float x){ return tanhf(x); }
#endif
#if defined(FASTMATH) || defined(FASTSIG)
__device__ __forceinline__ float sigm(float z){ return __fdividef(1.0f, 1.0f + __expf(-z)); }
#else
__device__ __forceinline__ float sigm(float z){ return 1.0f / (1.0f + expf(-z)); }
#endif
__device__ __forceinline__ unsigned int f2b(float f){ unsigned int u = __float_as_uint(f); u += 0x7fffU + ((u >> 16) & 1U); return u >> 16; }
__device__ __forceinline__ uint2 pack4(float a, float b, float c, float d){ return make_uint2(f2b(a) | (f2b(b) << 16), f2b(c) | (f2b(d) << 16)); }
__device__ __forceinline__ float4 unpack4(uint2 v){ return make_float4(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000U), __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xffff0000U)); }
__device__ __forceinline__ void madd4(float4& s, const float4 a, const float4 b){ s.x += a.x * b.x; s.y += a.y * b.y; s.z += a.z * b.z; s.w += a.w * b.w; }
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

struct Wp { float dw[27 * C]; float bd[C]; float P[2 * C * C]; float bp[2 * C]; };          // dw[tap * C + c], P[k * C + j] (k < 2C: output, j < C: input)

// OUT[c] += sum over the 27 taps of w[tap][c] * src[neighbour][c]; 4 channels per smem load; outside the grid the neighbour is the all-zero cell N
#define STEN(OUT, SRC, SIGN) \
    _Pragma("unroll") for (int tap = 0; tap < 27; tap++) { \
        const int off = (tap / 9 - 1) * G * G + ((tap / 3) % 3 - 1) * G + (tap % 3 - 1); \
        const int nb = ((mask >> ((SIGN) > 0 ? tap : 26 - tap)) & 1U) ? cell + (SIGN) * off : N; \
        _Pragma("unroll") for (int q = 0; q < C4; q++) { const float4 xq = SRC[nb * C4 + q]; \
            OUT[4 * q] += xq.x * w.dw[tap * C + 4 * q]; OUT[4 * q + 1] += xq.y * w.dw[tap * C + 4 * q + 1]; \
            OUT[4 * q + 2] += xq.z * w.dw[tap * C + 4 * q + 2]; OUT[4 * q + 3] += xq.w * w.dw[tap * C + 4 * q + 3]; } }

extern "C" __global__ void __launch_bounds__(N, 1)
pf5_forward(float* __restrict__ x, const float* __restrict__ u, float* __restrict__ h, const float* __restrict__ cellp, float* __restrict__ hear, const Wp w,
            int T, int t0, int t1, int first, float spont, unsigned int seed, float amin)
{
    extern __shared__ float4 sm4[];
    float4* Xs = sm4;
    const int b = blockIdx.x, cell = threadIdx.x;                         // one thread per cell of the grid
    if (cell < C4) Xs[N * C4 + cell] = make_float4(0.f, 0.f, 0.f, 0.f);
    PINIT
    const int zc = cell / (G * G), yc = (cell / G) % G, xc = cell % G; const unsigned int mask = nbmask(cell);
    float hv[C], cp[C];
    #pragma unroll
    for (int c = 0; c < C; c++) { hv[c] = (t0 > 0) ? h[(((size_t)b * T + (t0 - 1)) * C + c) * N + cell] : 0.f; cp[c] = cellp[c * N + cell]; }
    __syncthreads();
    for (int t = t0; t < t1; t++) {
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
            } else {
#ifdef NOLDX
                val = 0.25f + (float)(cell + c) * 1e-4f;                    // experiment: no global load
#else
                val = x[(base + c) * N + cell];
#endif
            }
            xv[c] = val;
        }
        #pragma unroll
        for (int q = 0; q < C4; q++) Xs[cell * C4 + q] = make_float4(xv[4 * q], xv[4 * q + 1], xv[4 * q + 2], xv[4 * q + 3]);
        PMARK(0)
        __syncthreads();
        PMARK(1)
        float yv[C];
        #pragma unroll
        for (int c = 0; c < C; c++) yv[c] = w.bd[c];
        STEN(yv, Xs, 1)
        PMARK(2)
        #pragma unroll
        for (int c = 0; c < C; c++) {
            float z0 = w.bp[c], z1 = w.bp[C + c];
            #pragma unroll
            for (int j = 0; j < C; j++) { z0 += w.P[c * C + j] * yv[j]; z1 += w.P[(C + c) * C + j] * yv[j]; }
            const float v = sigm(z1);
            const float hn = fmaxf(v, amin) * hv[c] + (1.f - v) * (z0 + cp[c]);
            hv[c] = hn;
            const size_t idx = (base + c) * N + cell;
            const float xn = xv[c] + tnh(hn);
#ifdef NOST
            if (xn == 1234.5f) { h[idx] = hn; x[idx] = xn; }                // experiment: no global stores
#else
            h[idx] = hn; x[idx] = xn;
#endif
            if (hear != nullptr && yc == 0) hear[(base + c) * (G * G) + zc * G + xc] = tnh(xn);
        }
        PMARK(3)
        __syncthreads();
        PMARK(4)
    }
    PFLUSH(0)
}

extern "C" __global__ void __launch_bounds__(N, 1)
pf5_backward(float* __restrict__ x, float* __restrict__ dx, const float* __restrict__ h, const float* __restrict__ cellp,
             const float* __restrict__ dtop, const float* __restrict__ dhear, float* __restrict__ carry_io,
             float* gDwT, float* gbd, float* gP, float* gbp, float* gcell, const Wp w, int T, int t0, int t1, float amin, int wst)
{
    extern __shared__ float4 sm4[];
    float4* Xs = sm4; float4* DY = Xs + (N + 1) * C4;
    uint2* DZ = (uint2*)(DY + (N + 1) * C4); uint2* YS = DZ + N * 2 * C4;                 // bfloat16, four per load
    float* ACC = (float*)(YS + N * C4);
    const int b = blockIdx.x, cell = threadIdx.x, warp = cell >> 5, lane = cell & 31;
    for (int i = cell; i < NACC; i += N) ACC[i] = 0.f;
    if (cell < C4) { Xs[N * C4 + cell] = make_float4(0.f, 0.f, 0.f, 0.f); DY[N * C4 + cell] = make_float4(0.f, 0.f, 0.f, 0.f); }
    const unsigned int mask = nbmask(cell);
    const int zc = cell / (G * G), yc = (cell / G) % G, xc = cell % G;
    PINIT
    float cp[C], carry[C], gc[C];
    #pragma unroll
    for (int c = 0; c < C; c++) { carry[c] = (t1 < T) ? carry_io[((size_t)b * C + c) * N + cell] : 0.f; gc[c] = 0.f; cp[c] = cellp[c * N + cell]; }
    __syncthreads();
    for (int t = t1 - 1; t >= t0; t--) {
        const size_t base = ((size_t)b * T + t) * C;
        const bool wg = (wst <= 1) || (((t + b) % wst) == 0);               // weight gradients only from every wst-th moment (each stream its own phase), scaled up at the end
        float th[C], hp[C], dxn[C], xl[C];
        #pragma unroll
        for (int c = 0; c < C; c++) {
            const size_t idx = (base + c) * N + cell;
#ifdef NOLDX
            const float hh = 0.3f + (float)(cell + c) * 1e-4f; hp[c] = 0.2f; float dv0 = 0.1f;                  // experiment: no global loads
            dxn[c] = dv0; th[c] = tnh(hh); xl[c] = 0.25f - th[c];
#else
            const float hh = h[idx]; hp[c] = (t > 0) ? h[idx - (size_t)C * N] : 0.f;
            float dv0 = (dtop != nullptr) ? dtop[(base + c) * (G * G) + yc * G + xc] : dx[idx];
            if (dhear != nullptr && yc == 0) dv0 += dhear[(base + c) * (G * G) + zc * G + xc];
            dxn[c] = dv0;
            th[c] = tnh(hh); xl[c] = x[idx] - th[c];
#endif
#ifdef NOST
            if (xl[c] == 1234.5f) x[idx] = xl[c];
#else
            x[idx] = xl[c];
#endif
        }
        #pragma unroll
        for (int q = 0; q < C4; q++) Xs[cell * C4 + q] = make_float4(xl[4 * q], xl[4 * q + 1], xl[4 * q + 2], xl[4 * q + 3]);
        PMARK(0)
        __syncthreads();
        PMARK(1)
        float yv[C];
        #pragma unroll
        for (int c = 0; c < C; c++) yv[c] = w.bd[c];
        STEN(yv, Xs, 1)
        PMARK(2)
        float dz[2 * C];
        #pragma unroll
        for (int c = 0; c < C; c++) {
            float z0 = w.bp[c], z1 = w.bp[C + c];
            #pragma unroll
            for (int j = 0; j < C; j++) { z0 += w.P[c * C + j] * yv[j]; z1 += w.P[(C + c) * C + j] * yv[j]; }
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
            for (int q = 0; q < C4; q++) YS[cell * C4 + q] = pack4(yv[4 * q], yv[4 * q + 1], yv[4 * q + 2], yv[4 * q + 3]);
        }
        float dy[C];
        #pragma unroll
        for (int j = 0; j < C; j++) { float s = 0.f;
            #pragma unroll
            for (int k = 0; k < 2 * C; k++) s += w.P[k * C + j] * dz[k];
            dy[j] = s; }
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
        float gxv[C];
        #pragma unroll
        for (int c = 0; c < C; c++) gxv[c] = dxn[c];
        STEN(gxv, DY, -1)
        #pragma unroll
        for (int c = 0; c < C; c++) {
#ifdef NOST
            if (gxv[c] == 1234.5f) dx[(base + c) * N + cell] = gxv[c];
#else
            dx[(base + c) * N + cell] = gxv[c];
#endif
        }
        PMARK(6)
        __syncthreads();
        PMARK(7)
    }
    PFLUSH(8)
    if (t0 > 0) {                                                     // what flows back to h_(t0-1): the next chunk of this layer starts from it
        #pragma unroll
        for (int c = 0; c < C; c++) carry_io[((size_t)b * C + c) * N + cell] = carry[c];
    }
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

# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
LD6 = r"""
__device__ __forceinline__ void ld6(float (&v)[2][C], const float* __restrict__ x, const float* __restrict__ u, const size_t base, const int p, const int yc, const int zc, const int first, const float spont, const unsigned int seed)
{
    const int xA = 2 * (p & 3);
    #pragma unroll
    for (int c = 0; c < C; c++) {
        if (first) {
            #pragma unroll
            for (int e = 0; e < 2; e++) {
                float val = (zc == 0) ? u[(base + c) * (G * G) + yc * G + xA + e] : 0.f;
                if (spont > 0.f) {                                           // spontaneous firing: 1% of the signals get a random kick of size spont (the same hash of the same cell as v5)
                    const unsigned int h1 = hash32(seed ^ hash32((unsigned int)((base + c) * N + 2 * p + e)));
                    if ((h1 >> 8) * (1.0f / 16777216.0f) < 0.01f) {
                        const unsigned int h2 = hash32(h1 + 0x9e3779b9U), h3 = hash32(h2 + 0x85ebca6bU);
                        val += spont * sqrtf(-2.f * logf(((h2 >> 8) + 1) * (1.0f / 16777217.0f))) * cosf(6.2831853f * (h3 >> 8) * (1.0f / 16777216.0f));
                    }
                }
                v[e][c] = val;
            }
        } else {
            const float2 q = *reinterpret_cast<const float2*>(&x[(base + c) * N + 2 * p]);
            v[0][c] = q.x; v[1][c] = q.y;
        }
    }
}
"""

# v6 = v5 with a faster FORWARD kernel: TWO cells (an x pair) per thread (N/2 threads per block).  The x of the 4 positions xA-1 .. xA+2 of a (z, y) row feed both cells: 12 shared loads per row instead of 18
# (-33% of the shared-memory traffic that limits the stencil).  The shared array has a zero HALO (10 x 10 x 10 cells, rows padded to 11 so that the 8 lanes of a LDS.128 quarter-warp hit 8 different bank groups): the
# stencil needs no neighbour tests and its addresses are immediate offsets.  The global loads of the NEXT moment are issued before the stencil of this one (x never depends on the recurrence).  Same maths as v5.
FWD6 = r"""
#if G != 8
#error pf6 needs G = 8
#endif
#define PXS (G + 3)
#define PZS ((G + 2) * PXS)
#define NPAD ((G + 2) * PZS)
#define XS6(z, y, x) (((z) + 1) * PZS + ((y) + 1) * PXS + (x) + 1)
""" + LD6 + r"""
// y[e][c] += sum over the 27 taps of w[tap][c] * x[neighbour of cell e][c]; cell 0 = (z, y, xA), cell 1 = (z, y, xA + 1); tap = 3 r + d, r = 3 (dz + 1) + (dy + 1), d = dx + 1; the taps are added in the order of v5
#define STEN6 \
    _Pragma("unroll") for (int r = 0; r < 9; r++) { \
        const int roff = (r / 3 - 1) * PZS + (r % 3 - 1) * PXS; \
        _Pragma("unroll") for (int q = 0; q < C4; q++) { \
            float4 xs[4]; \
            _Pragma("unroll") for (int j = 0; j < 4; j++) xs[j] = Xs[(pA + roff + j - 1) * C4 + q]; \
            _Pragma("unroll") for (int d = 0; d < 3; d++) { const int tap = r * 3 + d; \
                y[0][4 * q] += xs[d].x * w.dw[tap * C + 4 * q]; y[0][4 * q + 1] += xs[d].y * w.dw[tap * C + 4 * q + 1]; \
                y[0][4 * q + 2] += xs[d].z * w.dw[tap * C + 4 * q + 2]; y[0][4 * q + 3] += xs[d].w * w.dw[tap * C + 4 * q + 3]; \
                y[1][4 * q] += xs[d + 1].x * w.dw[tap * C + 4 * q]; y[1][4 * q + 1] += xs[d + 1].y * w.dw[tap * C + 4 * q + 1]; \
                y[1][4 * q + 2] += xs[d + 1].z * w.dw[tap * C + 4 * q + 2]; y[1][4 * q + 3] += xs[d + 1].w * w.dw[tap * C + 4 * q + 3]; } } }

extern "C" __global__ void __launch_bounds__(N / 2, 1)
pf6_forward(float* __restrict__ x, const float* __restrict__ u, float* __restrict__ h, const float* __restrict__ cellp, float* __restrict__ hear, const Wp w,
            int T, int t0, int t1, int first, float spont, unsigned int seed, float amin)
{
    extern __shared__ float4 sm4[];
    float4* Xs = sm4;
    const int b = blockIdx.x, p = threadIdx.x, yc = (p >> 2) & 7, zc = p >> 5, xA = 2 * (p & 3), cA = 2 * p;
    const int pA = XS6(zc, yc, xA);
    for (int i = p; i < NPAD * C4; i += N / 2) Xs[i] = make_float4(0.f, 0.f, 0.f, 0.f);          // the halo stays zero for ever, the interior is rewritten every moment
    PINIT
    float hv[2][C], cp[2][C], xv[2][C], xq[2][C];
    #pragma unroll
    for (int c = 0; c < C; c++) {
        #pragma unroll
        for (int e = 0; e < 2; e++) { hv[e][c] = (t0 > 0) ? h[(((size_t)b * T + (t0 - 1)) * C + c) * N + cA + e] : 0.f; cp[e][c] = cellp[c * N + cA + e]; }
    }
    ld6(xv, x, u, ((size_t)b * T + t0) * C, p, yc, zc, first, spont, seed);
    __syncthreads();
    for (int t = t0; t < t1; t++) {
        const size_t base = ((size_t)b * T + t) * C;
        if (t + 1 < t1) ld6(xq, x, u, base + C, p, yc, zc, first, spont, seed);                 // the next moment's input: in flight during this moment's stencil and pointwise work
        #pragma unroll
        for (int q = 0; q < C4; q++) {
            Xs[pA * C4 + q] = make_float4(xv[0][4 * q], xv[0][4 * q + 1], xv[0][4 * q + 2], xv[0][4 * q + 3]);
            Xs[(pA + 1) * C4 + q] = make_float4(xv[1][4 * q], xv[1][4 * q + 1], xv[1][4 * q + 2], xv[1][4 * q + 3]);
        }
        PMARK(0)
        __syncthreads();
        PMARK(1)
        float y[2][C];
        #pragma unroll
        for (int c = 0; c < C; c++) { y[0][c] = w.bd[c]; y[1][c] = w.bd[c]; }
        STEN6
        PMARK(2)
        __syncthreads();                                                                           // everybody has read Xs: the next moment may overwrite it
        PMARK(4)
        #pragma unroll
        for (int c = 0; c < C; c++) {
            float z0[2], z1[2], hn[2], xn[2];
            z0[0] = z0[1] = w.bp[c]; z1[0] = z1[1] = w.bp[C + c];
            #pragma unroll
            for (int j = 0; j < C; j++) { const float pa = w.P[c * C + j], pb = w.P[(C + c) * C + j];
                z0[0] += pa * y[0][j]; z0[1] += pa * y[1][j]; z1[0] += pb * y[0][j]; z1[1] += pb * y[1][j]; }
            #pragma unroll
            for (int e = 0; e < 2; e++) {
                const float v = sigm(z1[e]);
                hn[e] = fmaxf(v, amin) * hv[e][c] + (1.f - v) * (z0[e] + cp[e][c]);
                hv[e][c] = hn[e];
                xn[e] = xv[e][c] + tnh(hn[e]);
            }
            const size_t idx = (base + c) * N + cA;
            *reinterpret_cast<float2*>(&h[idx]) = make_float2(hn[0], hn[1]);
            *reinterpret_cast<float2*>(&x[idx]) = make_float2(xn[0], xn[1]);
            if (hear != nullptr && yc == 0) *reinterpret_cast<float2*>(&hear[(base + c) * (G * G) + zc * G + xA]) = make_float2(tnh(xn[0]), tnh(xn[1]));
        }
        PMARK(3)
        #pragma unroll
        for (int c = 0; c < C; c++) { xv[0][c] = xq[0][c]; xv[1][c] = xq[1][c]; }
    }
    PFLUSH(0)
}
"""
_i6 = CUDA_SRC5.index('extern "C" __global__ void __launch_bounds__(N, 1)\npf5_forward')
_j6 = CUDA_SRC5.index('extern "C" __global__ void __launch_bounds__(N, 1)\npf5_backward')
CUDA_SRC6 = CUDA_SRC5[:_i6] + FWD6 + "\n" + CUDA_SRC5[_j6:].replace("pf5_backward", "pf6_backward")

# ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# v7 / v8 = v6 + SOFTWARE PIPELINING across moments.  The stencil of moment t+1 does not depend on anything computed in moment t (x is the input of the layer; only the cheap gating recurrence runs through h), so one
# iteration computes the stencil of moment n+1 AND the pointwise part of moment n in the same instruction stream (two independent chains: the shared-memory-bound stencil can fill the latency gaps of the
# FMA/MUFU-bound pointwise part - the phases no longer run one after the other behind barriers).  Two shared buffers of x (rows padded only in x; rows outside the grid point at an all-zero row), ONE barrier
# per moment; the x of moments n+2, n+3 are already in flight (global loads) or in the buffer.  The last moment of a launch has no stencil to overlap with (a launch of 16 moments amortises that).
# EC = cells per thread: 2 (v7: 256 threads, 8 warps) or 1 (v8: 512 threads, 16 warps, <= 128 registers)
FWD7 = r"""
#if G != 8
#error pf7 needs G = 8
#endif
#ifndef EC
#define EC 2
#endif
#define XP (G / EC)
#define NPOS (EC + 2)
#define RS 11
#define NROWS (G * G + 1)
#define BUF (NROWS * RS * C4)

__device__ __forceinline__ void ld7(float (&v)[EC][C], const float* __restrict__ x, const float* __restrict__ u, const size_t base, const int p, const int yc, const int zc, const int first, const float spont, const unsigned int seed)
{
    const int xA = EC * (p % XP);
    #pragma unroll
    for (int c = 0; c < C; c++) {
        if (first) {
            #pragma unroll
            for (int e = 0; e < EC; e++) {
                float val = (zc == 0) ? u[(base + c) * (G * G) + yc * G + xA + e] : 0.f;
                if (spont > 0.f) {                                           // spontaneous firing: 1% of the signals get a random kick of size spont (the same hash of the same cell as v5)
                    const unsigned int h1 = hash32(seed ^ hash32((unsigned int)((base + c) * N + EC * p + e)));
                    if ((h1 >> 8) * (1.0f / 16777216.0f) < 0.01f) {
                        const unsigned int h2 = hash32(h1 + 0x9e3779b9U), h3 = hash32(h2 + 0x85ebca6bU);
                        val += spont * sqrtf(-2.f * logf(((h2 >> 8) + 1) * (1.0f / 16777217.0f))) * cosf(6.2831853f * (h3 >> 8) * (1.0f / 16777216.0f));
                    }
                }
                v[e][c] = val;
            }
        } else {
#if EC == 2
            const float2 q = *reinterpret_cast<const float2*>(&x[(base + c) * N + 2 * p]);
            v[0][c] = q.x; v[1][c] = q.y;
#else
            v[0][c] = x[(base + c) * N + p];
#endif
        }
    }
}

// Y[e][c] = bd[c] + sum over the 27 taps of w[tap][c] * x[neighbour of cell e][c]; XB = the buffer, rb[r] = float4 index of the first of the EC + 2 x positions of neighbour row r (the all-zero row outside the grid)
#define STEN7(Y, XB) \
    _Pragma("unroll") for (int c = 0; c < C; c++) { _Pragma("unroll") for (int e = 0; e < EC; e++) Y[e][c] = w.bd[c]; } \
    _Pragma("unroll") for (int r = 0; r < 9; r++) { \
        _Pragma("unroll") for (int q = 0; q < C4; q++) { \
            float4 xs[NPOS]; \
            _Pragma("unroll") for (int j = 0; j < NPOS; j++) xs[j] = (XB)[rb[r] + C4 * j + q]; \
            _Pragma("unroll") for (int d = 0; d < 3; d++) { const int tap = r * 3 + d; \
                _Pragma("unroll") for (int e = 0; e < EC; e++) { \
                    Y[e][4 * q] += xs[d + e].x * w.dw[tap * C + 4 * q]; Y[e][4 * q + 1] += xs[d + e].y * w.dw[tap * C + 4 * q + 1]; \
                    Y[e][4 * q + 2] += xs[d + e].z * w.dw[tap * C + 4 * q + 2]; Y[e][4 * q + 3] += xs[d + e].w * w.dw[tap * C + 4 * q + 3]; } } } }

// the pointwise part of the moment whose y is Y and whose own x (all cells of this thread) is in the buffer XW; BASE = ((b * T + t) * C)
#define POINT7(Y, XW, BASE) \
    { float xo[EC][C]; \
      _Pragma("unroll") for (int q = 0; q < C4; q++) { \
          _Pragma("unroll") for (int e = 0; e < EC; e++) { const float4 a0 = (XW)[own + e * C4 + q]; \
              xo[e][4 * q] = a0.x; xo[e][4 * q + 1] = a0.y; xo[e][4 * q + 2] = a0.z; xo[e][4 * q + 3] = a0.w; } } \
      _Pragma("unroll") for (int c = 0; c < C; c++) { \
        float z0[EC], z1[EC], hn[EC], xn[EC]; \
        _Pragma("unroll") for (int e = 0; e < EC; e++) { z0[e] = w.bp[c]; z1[e] = w.bp[C + c]; } \
        _Pragma("unroll") for (int j = 0; j < C; j++) { const float pa = w.P[c * C + j], pb = w.P[(C + c) * C + j]; \
            _Pragma("unroll") for (int e = 0; e < EC; e++) { z0[e] += pa * Y[e][j]; z1[e] += pb * Y[e][j]; } } \
        _Pragma("unroll") for (int e = 0; e < EC; e++) { \
            const float v = sigm(z1[e]); \
            hn[e] = fmaxf(v, amin) * hv[e][c] + (1.f - v) * (z0[e] + cp[e][c]); \
            hv[e][c] = hn[e]; \
            xn[e] = xo[e][c] + tnh(hn[e]); } \
        const size_t idx = ((BASE) + c) * N + cA; \
        STORE7(BASE) } }

#if EC == 2
#define STORE7(BASE) \
        *reinterpret_cast<float2*>(&h[idx]) = make_float2(hn[0], hn[1]); \
        *reinterpret_cast<float2*>(&x[idx]) = make_float2(xn[0], xn[1]); \
        if (hear != nullptr && yc == 0) *reinterpret_cast<float2*>(&hear[((BASE) + c) * (G * G) + zc * G + xA]) = make_float2(tnh(xn[0]), tnh(xn[1]));
#else
#define STORE7(BASE) \
        h[idx] = hn[0]; x[idx] = xn[0]; \
        if (hear != nullptr && yc == 0) hear[((BASE) + c) * (G * G) + zc * G + xA] = tnh(xn[0]);
#endif

// write the registers XQ (all own cells) into the buffer XW
#define WRITE7(XW, XQ) \
    _Pragma("unroll") for (int q = 0; q < C4; q++) { \
        _Pragma("unroll") for (int e = 0; e < EC; e++) (XW)[own + e * C4 + q] = make_float4(XQ[e][4 * q], XQ[e][4 * q + 1], XQ[e][4 * q + 2], XQ[e][4 * q + 3]); }

extern "C" __global__ void __launch_bounds__(N / EC, 1)
pf7_forward(float* __restrict__ x, const float* __restrict__ u, float* __restrict__ h, const float* __restrict__ cellp, float* __restrict__ hear, const Wp w,
            int T, int t0, int t1, int first, float spont, unsigned int seed, float amin)
{
    extern __shared__ float4 sm4[];
    float4* Xs = sm4;
    const int b = blockIdx.x, p = threadIdx.x, yc = (p / XP) & 7, zc = p / (XP * G), xA = EC * (p % XP), cA = EC * p;
    const int own = ((zc * G + yc) * RS + xA + 1) * C4;                      // float4 index of this thread's first cell in a buffer (next cell: + C4)
    int rb[9];
    #pragma unroll
    for (int r = 0; r < 9; r++) { const int z2 = zc + r / 3 - 1, y2 = yc + r % 3 - 1;
        rb[r] = (((unsigned)z2 < (unsigned)G && (unsigned)y2 < (unsigned)G) ? (z2 * G + y2) : (NROWS - 1)) * RS * C4 + xA * C4; }
    for (int i = p; i < 2 * BUF; i += N / EC) Xs[i] = make_float4(0.f, 0.f, 0.f, 0.f);          // the halo and the zero row stay zero for ever
    PINIT
    float hv[EC][C], cp[EC][C], xq[EC][C], y[EC][C], yn[EC][C];
    #pragma unroll
    for (int c = 0; c < C; c++) {
        #pragma unroll
        for (int e = 0; e < EC; e++) { hv[e][c] = (t0 > 0) ? h[(((size_t)b * T + (t0 - 1)) * C + c) * N + cA + e] : 0.f; cp[e][c] = cellp[c * N + cA + e]; }
    }
    const int nT = t1 - t0; const size_t base0 = ((size_t)b * T + t0) * C;
    ld7(xq, x, u, base0, p, yc, zc, first, spont, seed); WRITE7(Xs, xq)
    if (nT > 1) { ld7(xq, x, u, base0 + C, p, yc, zc, first, spont, seed); WRITE7(Xs + BUF, xq) }
    if (nT > 2) ld7(xq, x, u, base0 + 2 * C, p, yc, zc, first, spont, seed);
    __syncthreads();
    PMARK(0)
    STEN7(y, Xs)
    PMARK(1)
    for (int n = 0; n < nT - 1; n++) {
        const size_t base = base0 + (size_t)n * C;
        const float4* xb1 = Xs + ((n + 1) & 1) * BUF; float4* xw = Xs + (n & 1) * BUF;
        STEN7(yn, xb1)                                                                             // stencil of moment n + 1 ...
        POINT7(y, xw, base)                                                                        // ... and pointwise part of moment n: independent, interleaved by the compiler
        PMARK(2)
        if (n + 2 < nT) { WRITE7(xw, xq) }                                                         // x of moment n + 2 into the buffer that was read for moment n
        if (n + 3 < nT) ld7(xq, x, u, base + 3 * C, p, yc, zc, first, spont, seed);               // x of moment n + 3 in flight for a whole moment
        __syncthreads();
        PMARK(3)
        #pragma unroll
        for (int c = 0; c < C; c++) { _Pragma("unroll") for (int e = 0; e < EC; e++) y[e][c] = yn[e][c]; }
    }
    { const size_t base = base0 + (size_t)(nT - 1) * C; const float4* xw = Xs + ((nT - 1) & 1) * BUF; POINT7(y, xw, base) }
    PMARK(4)
    PFLUSH(0)
}
"""
_i7 = CUDA_SRC5.index('extern "C" __global__ void __launch_bounds__(N, 1)\npf5_forward')
_j7 = CUDA_SRC5.index('extern "C" __global__ void __launch_bounds__(N, 1)\npf5_backward')
CUDA_SRC7 = CUDA_SRC5[:_i7] + FWD7 + "\n" + CUDA_SRC5[_j7:].replace("pf5_backward", "pf7_backward")

_MOD4 = {}
DELTA = [8]                  # moments per kernel launch
FAST = [""]                  # extra #defines of the kernels: "" accurate | "FASTSIG" | "FASTMATH" (fast sigmoid + exp-form tanh) | "FASTMATH FASTTANH" (hardware tanh too)


def _ver(): return pf.IMPL[0] if pf.IMPL[0] in (5, 6, 7, 8) else 4


def shared_bytes5(C, G, back):
    N = G ** 3; C4 = C // 4
    if not back: return (N + 1) * C4 * 16
    return 2 * (N + 1) * C4 * 16 + N * 3 * C4 * 8 + (27 * C + 2 * C * C + 3 * C) * 4


def shared_bytes_v(ver, C, G, back):
    """dynamic shared memory of the kernels of version ver (v6 forward: the zero-halo array of 10 x 10 x 11 cells)"""
    if ver == 6 and not back: return (G + 2) * (G + 2) * (G + 3) * (C // 4) * 16
    if ver in (7, 8) and not back: return 2 * (G * G + 1) * 11 * (C // 4) * 16           # two buffers of 65 rows x 11 cells
    return shared_bytes5(C, G, back) if ver >= 5 else pf.shared_bytes2(C, G, back)


def threads_v(ver, N, back):
    return N // 2 if (ver in (6, 7) and not back) else N


def load4(C, G, flags="", prof=False, ver=4):
    import ca_persistent as cap
    flags = " ".join(sorted(flags.split())) if isinstance(flags, str) else ("FASTMATH" if flags else "")
    key = (C, G, flags, bool(prof), ver)
    if key in _MOD4: return _MOD4[key]
    torch.cuda.init(); torch.zeros(1, device="cuda")
    maj, mnr = torch.cuda.get_device_capability()
    src = ("#define PROF 1\n" if prof else "") + ("#define EC 1\n" if ver == 8 else "") + "".join(f"#define {f} 1\n" for f in flags.split()) + {4: CUDA_SRC4, 5: CUDA_SRC5, 6: CUDA_SRC6, 7: CUDA_SRC7, 8: CUDA_SRC7}[ver].replace("__C__", str(C)).replace("__G__", str(G))
    cub, log = cap.compile_cubin(f"sm_{maj}{mnr}", src)
    cu = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")
    mod = ctypes.c_void_p(); r = cu.cuModuleLoadData(ctypes.byref(mod), cub)
    if r: raise RuntimeError(f"cuModuleLoadData failed: {r}")
    fns = []
    for name, back in ((f"pf{7 if ver == 8 else ver}_forward", False), (f"pf{7 if ver == 8 else ver}_backward", True)):
        f = ctypes.c_void_p(); r = cu.cuModuleGetFunction(ctypes.byref(f), mod, name.encode())
        if r: raise RuntimeError(f"cuModuleGetFunction {name}: {r}")
        r = cu.cuFuncSetAttribute(f, 8, ctypes.c_int(shared_bytes_v(ver, C, G, back) + (128 if prof else 0)))
        if r: raise RuntimeError(f"cuFuncSetAttribute(max dynamic shared) failed: {r}")
        fns.append(f)
    _MOD4[key] = (fns[0], fns[1], cu, mod)
    return _MOD4[key]


class _Launch:
    """a kernel launch whose argument array is built once; the caller changes the ctypes ints it passed in (t0, t1) between launches"""
    def __init__(self, cu, fn, blocks, nt, shared, args):
        self.cu, self.fn, self.blocks, self.nt, self.shared, self.args = cu, fn, blocks, nt, shared, args          # args keeps the tensors alive
        self.hold = []
        for a in args:
            if torch.is_tensor(a): self.hold.append(ctypes.c_void_p(a.data_ptr()))
            elif isinstance(a, (ctypes._SimpleCData, ctypes.Array)): self.hold.append(a)
            elif isinstance(a, int): self.hold.append(ctypes.c_int(a))
            else: self.hold.append(ctypes.c_float(a))
        self.ptrs = (ctypes.c_void_p * len(self.hold))(*[ctypes.cast(ctypes.byref(h), ctypes.c_void_p) for h in self.hold])

    def __call__(self, stream):
        r = self.cu.cuLaunchKernel(self.fn, self.blocks, 1, 1, self.nt, 1, 1, self.shared, stream, self.ptrs, None)
        if r: raise RuntimeError(f"cuLaunchKernel failed: {r}")


def _null(): return ctypes.c_void_p(0)


def host_weights(ps):
    """v5: the weights of every layer on the host as one (L, 27C + C + 2C^2 + 2C) float32 array, in the order of struct Wp (dw[tap][c], bd, P, bp): ONE device->host copy"""
    return torch.stack([torch.cat([p[0].t().contiguous().flatten(), p[1].flatten(), p[2].flatten(), p[3].flatten()]) for p in ps]).float().cpu().numpy()


def _wstruct(row): return (ctypes.c_float * row.shape[0]).from_buffer_copy(row.tobytes())


class FwdPlan:
    """all layers over all moments, chunk by chunk: x (B,T,C,N) is overwritten layer by layer (as in v2), hs[l] gets h of layer l, hear (B,T,C*G*G) gets tanh(face y=0) after layer hear_at"""
    def __init__(self, x, u, hs, ps, spont, seed, amin, G, hear_at, hear, wh=None):
        B, self.T, C, N = x.shape; L = len(ps); ver = _ver(); fwd, _, cu, _m = load4(C, G, FAST[0], ver=ver); sh = shared_bytes_v(ver, C, G, False); self.cs = []
        if ver >= 5 and wh is None: wh = host_weights(ps)
        for l in range(L):
            Dw, bd, P, bp, cellp = ps[l]; t0, t1 = ctypes.c_int(0), ctypes.c_int(0); hp_ = hear if (l == hear_at and hear is not None) else _null()
            tail = [int(self.T), t0, t1, int(l == 0), float(spont if l == 0 else 0.0), ctypes.c_uint(seed & 0xFFFFFFFF), float(amin)]
            args = [x, u, hs[l], cellp, hp_, _wstruct(wh[l])] + tail if ver >= 5 else [x, u, hs[l], Dw.t().contiguous(), bd, P, bp, cellp, hp_] + tail
            self.cs.append((_Launch(cu, fwd, B, threads_v(ver, N, False), sh, args), t0, t1))

    def run(self, delta=None):
        delta = max(1, int(DELTA[0] if delta is None else delta)); stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        for a in range(0, self.T, delta):
            b_ = min(self.T, a + delta)
            for ln, t0, t1 in self.cs: t0.value, t1.value = a, b_; ln(stream)


class BwdPlan:
    """backward of the whole stack, chunk by chunk from the last moments: dtop (B,T,C*G*G) = gradient of the top layer's output (same for every z; dx is not read for the top layer), dh = extra gradient of the
    output of layer hear_at on the face y=0 (B,T,C*G*G) or None.  grads() gives the gradients, 5 per layer, in layer order; dx ends as the gradient of the input (x of layer 0)"""
    def __init__(self, x, dx, hs, ps, dtop, dh, hear_at, amin, G, wst, wh=None):
        B, self.T, C, N = x.shape; L = len(ps); self.L = L; ver = _ver(); _, bwd, cu, _m = load4(C, G, FAST[0], ver=ver); sh = shared_bytes_v(ver, C, G, True)
        self.carry = torch.empty(L, B, C, N, device=x.device, dtype=x.dtype); self.cs, self.gr = [], []
        if ver >= 5 and wh is None: wh = host_weights(ps)
        for l in range(L):
            Dw, bd, P, bp, cellp = ps[l]; gDwT = torch.zeros(27, C, device=x.device, dtype=x.dtype); g = [torch.zeros_like(q) for q in ps[l]]; t0, t1 = ctypes.c_int(0), ctypes.c_int(0)
            dtp = dtop if l == L - 1 else _null(); dhp = dh if (l == hear_at and dh is not None) else _null(); tail = [int(self.T), t0, t1, float(amin), int(wst)]
            if ver >= 5: args = [x, dx, hs[l], cellp, dtp, dhp, self.carry[l], gDwT, g[1], g[2], g[3], g[4], _wstruct(wh[l])] + tail
            else: args = [x, dx, hs[l], Dw.t().contiguous(), bd, P, P.t().contiguous(), bp, cellp, dtp, dhp, self.carry[l], gDwT, g[1], g[2], g[3], g[4]] + tail
            self.cs.append((_Launch(cu, bwd, B, N, sh, args), t0, t1)); self.gr.append((g, gDwT))

    def run(self, delta=None):
        delta = max(1, int(DELTA[0] if delta is None else delta)); stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        for b_ in range(self.T, 0, -delta):
            a = max(0, b_ - delta)
            for l in range(self.L - 1, -1, -1): ln, t0, t1 = self.cs[l]; t0.value, t1.value = a, b_; ln(stream)

    def grads(self):
        flat = []
        for g, gDwT in self.gr: g[0] += gDwT.t(); flat += g
        return flat


def run_forward(x, u, hs, ps, spont, seed, amin, G, hear_at, hear, delta=None, wh=None): FwdPlan(x, u, hs, ps, spont, seed, amin, G, hear_at, hear, wh).run(delta)


def run_backward(x, dx, hs, ps, dtop, dh, hear_at, amin, G, wst, delta=None, wh=None):
    p = BwdPlan(x, dx, hs, ps, dtop, dh, hear_at, amin, G, wst, wh); p.run(delta); return p.grads()


def core_forward(ctx, u, G, spont, amin, seed, keep, hear_at, ps, B, T, C, N, L):
    """PipesCore.forward for kernels v4 / v5 (called from pipes_fast.PipesCore)"""
    buf = pf.SCRATCH.take(L, B, T, C, N, u); pooled = buf is not None
    if not pooled: buf = [u.new_empty(B, T, C, N) for _ in range(L + 2)]
    x = buf[0]; hs = [buf[1 + l] for l in range(L)]
    hear = u.new_empty(B, T, C * G * G) if 0 <= hear_at < L else None
    wh = host_weights(ps) if _ver() >= 5 else None
    run_forward(x, u, hs, ps, spont, seed, amin, G, hear_at, hear, wh=wh)
    feats = torch.tanh(x.view(B, T, C, G, G, G).mean(3)).reshape(B, T, C * G * G)
    ctx.x, ctx.hs, ctx.ps, ctx.G, ctx.amin, ctx.backend, ctx.dx, ctx.pooled = x, hs, ps, G, amin, "cuda", buf[L + 1], pooled
    ctx.hear_at = hear_at; ctx.impl4 = True; ctx.wh = wh; ctx.save_for_backward(feats, hear)
    if not keep:
        if pooled: pf.SCRATCH.busy = False
        ctx.x = ctx.hs = ctx.dx = None
    return feats, hear


def core_backward(ctx, dfeats, dhear):
    feats, hear = ctx.saved_tensors; x, hs, ps, G, amin = ctx.x, ctx.hs, ctx.ps, ctx.G, ctx.amin
    B, T, C, N = x.shape; L = len(ps)
    dtop = (dfeats.to(x.dtype) * (1 - feats * feats) / G).contiguous()
    dh = (dhear.to(x.dtype) * (1 - hear * hear)).contiguous() if (hear is not None and dhear is not None) else None
    flat = run_backward(x, ctx.dx, hs, ps, dtop, dh, ctx.hear_at, amin, G, int(pf.WST[0]), wh=ctx.wh)
    du = ctx.dx.view(B, T, C, G, G, G)[:, :, :, 0].clone()
    if ctx.pooled: pf.SCRATCH.busy = False
    ctx.x = ctx.hs = ctx.ps = ctx.dx = None
    return (du, None, None, None, None, None, None, None) + tuple(flat)


# ------------------------------------------------------------------------------------------------ real batches of the real model: kernels v2 against v4
def real_check(path="out/q2T4m.pt", data="data_p17r.pt", device="cuda", B=20, T=512, wst=4, variants=((4, 512, ""), (4, 8, ""), (5, 8, ""), (5, 8, "FASTSIG"), (5, 8, "FASTMATH"))):
    """python stream.py pv4real [model] [data] : the real model (spontaneous firing on, bf16 autocast as in training), one real batch: loss and EVERY gradient with kernels v2 and v4 / v5 (time of a forward+backward is
    indicative only: the clock of the laptop falls while it runs; stream.py pv4 is the interleaved timing)"""
    import stream, random as _r
    torch.manual_seed(0); dev = device
    ck = torch.load(path, map_location="cpu"); cfg = dict(ck["cfg"], spont=0.03)
    m = stream.build(cfg); m.load_state_dict(ck["model"]); m = m.to(dev); m.fast_core = True; m.ckpt = False; m.train()
    stream.STRIDE = 2; stream.S = 2; stream.LATENCY = 12; stream.GAP_SCALE = 1.0; stream.TCAP = T
    items, st = stream.load_items(data, ["v0"], 2); sil = ((st["floor"] - st["mean"]) / st["std"])[None]
    _r.seed(3); torch.manual_seed(3)
    M, FB, TG, wins = stream.batch(items, sil, B, 3, 0.0); M, FB, TG = M.to(dev), FB.to(dev), TG.to(dev)
    torch.backends.cudnn.allow_tf32 = True; torch.backends.cuda.matmul.allow_tf32 = True
    print(f"device {torch.cuda.get_device_name(0)} | model {path} | data {data} | batch {tuple(M.shape)} wst {wst}", flush=True); print("gpu now:", _gpu_line(), flush=True)
    def run(impl, delta, flags="", reps=3):
        pf.IMPL[0] = impl; pf.WST[0] = wst; FAST[0] = flags
        if delta: DELTA[0] = delta
        out = None
        for r in range(reps + 1):
            if r == 1: torch.cuda.synchronize(); t0 = time.time()
            m.zero_grad(); torch.manual_seed(7)
            with torch.autocast("cuda", dtype=torch.bfloat16): o = m(M, FB)
            loss = F.cross_entropy(o[0].float().reshape(-1, 257), TG.reshape(-1), ignore_index=-100); loss.backward()
            if r == 0: out = ({n_: p.grad.detach().clone().float() for n_, p in m.named_parameters() if p.grad is not None}, float(loss.detach()))
        torch.cuda.synchronize(); return out, (time.time() - t0) / reps
    try:
        (g0, l0), t_ref = run(2, None); print(f"kernels v2                 : loss {l0:.6f} | {t_ref * 1000:6.0f} ms per forward+backward (everything: ear, pipes, speech area, loss)", flush=True)
        for impl, d, flags in variants:
            try:
                (g1, l1), t1 = run(impl, d, flags)
                line = f"kernels v{impl} chunk {d:3d} {flags or 'accurate':9s}: loss {l1:.6f} (diff {abs(l1 - l0):.1e}) | {t1 * 1000:6.0f} ms ({t_ref / t1:.2f}x)"
                for lab, sel in (("pipes layers", lambda n: n.startswith("layers.")), ("everything else", lambda n: not n.startswith("layers."))):
                    a_ = torch.cat([g0[n].flatten() for n in g0 if sel(n)]); b_ = torch.cat([g1[n].flatten() for n in g0 if sel(n)])
                    line += f" | {lab}: rel.err {float((a_ - b_).norm() / a_.norm().clamp(min=1e-12)):.1e} cos {float((a_ * b_).sum() / (a_.norm() * b_.norm()).clamp(min=1e-12)):.6f}"
                print(line, flush=True)
            except Exception as e: print(f"kernels v{impl} chunk {d} {flags}: FAILED {str(e)[:500]}", flush=True)
    finally: pf.IMPL[0] = 2; pf.WST[0] = 1; FAST[0] = ""
    print("gpu after:", _gpu_line(), flush=True); print(f"GPU memory peak allocated {torch.cuda.max_memory_allocated() / 1e9:.2f} GB, reserved {torch.cuda.memory_reserved() / 1e9:.2f} GB", flush=True)
    print("PV4REAL DONE", flush=True)


# ------------------------------------------------------------------------------------------------ bench: the kernels against each other, INTERLEAVED (the laptop's clock falls from 2.4 to 1.3 GHz within a minute of work: a variant timed later looks slower)
def _gpu_line():
    import subprocess
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu,clocks.sm,clocks.max.sm,clocks.mem,clocks.max.mem,power.draw,clocks_event_reasons.active", "--format=csv,noheader"], capture_output=True, text=True, timeout=8)
        return r.stdout.strip() if r.returncode == 0 else "nvidia-smi: " + r.stderr.strip()[:100]
    except Exception as e: return f"nvidia-smi failed: {e}"


def profile(B=20, T=512, wst=4, G=8, C=12, ver=5, flags="", reps=3):
    """python stream.py pprof5 [wst] [flags] [ver] : cycles per moment spent in each phase of the v5 (or v4) kernels (clock64 of thread 0 of block 0), training shape, ONE launch over all T moments of one layer.
    reps launches are timed, the clock of the card is printed before and after (it falls while the card is hot: compare only the shares of the phases)"""
    torch.cuda.init(); N = G ** 3; dev = "cuda"
    fwd, bwd, cu, mod = load4(C, G, flags, prof=True, ver=ver)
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
    gDwT = torch.zeros(27, C, device=dev); g1 = torch.zeros(C, device=dev); g2 = torch.zeros(2 * C, C, device=dev); g3 = torch.zeros(2 * C, device=dev); g4 = torch.zeros(C, N, device=dev); carry = torch.zeros(B, C, N, device=dev)
    t0, t1 = ctypes.c_int(0), ctypes.c_int(T)
    if ver >= 5:
        ws = _wstruct(host_weights([(Dw, bd, P, bp, cellp)])[0])
        fa = [x, u, h, cellp, _null(), ws, int(T), t0, t1, 0, 0.0, ctypes.c_uint(1), 0.05]
        ba = [x, dx, h, cellp, _null(), _null(), carry, gDwT, g1, g2, g3, g4, ws, int(T), t0, t1, 0.05, int(wst)]
        sf, sb = shared_bytes_v(ver, C, G, False), shared_bytes_v(ver, C, G, True)
    else:
        fa = [x, u, h, Dw.t().contiguous(), bd, P, bp, cellp, _null(), int(T), t0, t1, 0, 0.0, ctypes.c_uint(1), 0.05]
        ba = [x, dx, h, Dw.t().contiguous(), bd, P, P.t().contiguous(), bp, cellp, _null(), _null(), carry, gDwT, g1, g2, g3, g4, int(T), t0, t1, 0.05, int(wst)]
        sf, sb = pf.shared_bytes2(C, G, False), pf.shared_bytes2(C, G, True)
    lf, lb = _Launch(cu, fwd, B, threads_v(ver, N, False), sf + 128, fa), _Launch(cu, bwd, B, threads_v(ver, N, True), sb + 128, ba); stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    print(f"device {torch.cuda.get_device_name(0)} | kernels v{ver} {flags or 'accurate'} | B={B} T={T} wst={wst} | gpu now: {_gpu_line()}", flush=True)
    for name, ln, off, labels in (("FORWARD", lf, 0, ["global loads + Xs store", "barrier 1", "stencil (27 taps)", "pointwise + gating + global stores", "barrier 2"]),
                                  ("BACKWARD", lb, 8, ["global loads + rebuild + Xs store", "barrier 1", "recompute stencil", "pointwise, gating, dz, dy, DZ/YS/DY stores", "barrier 2", "weight-gradient items", "transposed stencil + dx stores", "barrier 3"])):
        for _ in range(2): ln(stream)
        torch.cuda.synchronize(); e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True); e0.record()
        for _ in range(reps): ln(stream)
        e1.record(); torch.cuda.synchronize(); ms = e0.elapsed_time(e1) / reps
        pr = read_prof(); cyc = pr[off:off + len(labels)]; tot = sum(cyc) / T                      # the counters are those of the LAST launch (PINIT zeroes them, PFLUSH overwrites)
        print(f"{name}: {ms:.2f} ms for {T} moments = {ms / T * 1000:.1f} us per moment | thread 0 of block 0: {tot:.0f} cycles per moment (implied clock {tot * T / (ms * 1e-3) / 1e9:.2f} GHz)", flush=True)
        for lab, c in zip(labels, cyc): print(f"    {lab:46s} {c / T:8.0f} cycles per moment  {100 * c / max(sum(cyc), 1):5.1f}%", flush=True)
    print("gpu after:", _gpu_line(), flush=True); print("PPROF5 DONE", flush=True)


VARIANTS = [("v2 production", 2, None, ""), ("v4 chunk 512", 4, 512, ""), ("v4 chunk 16", 4, 16, ""), ("v4 chunk 8", 4, 8, ""), ("v5 chunk 512", 5, 512, ""), ("v5 chunk 16", 5, 16, ""), ("v5 chunk 8", 5, 8, ""),
            ("v5 chunk 8 fastsig", 5, 8, "FASTSIG"), ("v5 chunk 8 fastmath", 5, 8, "FASTMATH"), ("v5 chunk 512 fastmath", 5, 512, "FASTMATH")]


def parse_variants(spec):
    """'2,5-8-x,5-16-FASTSIG,5-8-FASTMATH.FASTTANH' -> [(label, impl, chunk, flags)]: token = impl[-chunk[-flags]] ('x' = no flags, '.' joins several flags); '2' is the reference and keeps the label 'v2 production'"""
    out = []
    for tok in spec.split(","):
        p = tok.split("-"); impl = int(p[0]); d = int(p[1]) if len(p) > 1 else None; fl = " ".join(p[2].split(".")) if len(p) > 2 and p[2] != "x" else ""
        out.append(("v2 production" if impl == 2 else f"v{impl} chunk {d} {fl}".strip(), impl, d, fl))
    return out


def bench(B=20, T=512, wst=4, G=8, C=12, L=6, rounds=10, seed=3, variants=None, heat=0):
    """python stream.py pv4 [wst] [rounds] [variants] [heat s] : the whole stack (PipesCore) at the training shape.  Every variant is run once per round, the order rotating; per variant: the best and the median time AND the
    median of the ratio to kernels v2 measured in the same round (immune to the clock drift); results (feats, hear, gradients) of every variant against v2 from the warm-up round.  heat > 0: the production kernels run
    that many seconds first, so that the timed rounds happen at the hot, power-limited clock of a real training run"""
    dev = "cuda"; N = G ** 3; hear_at = L // 2; V = variants or VARIANTS
    props = torch.cuda.get_device_properties(0)
    print(f"device {props.name} | SMs {props.multi_processor_count} | L2 {getattr(props, 'L2_cache_size', 'n/a')} | B={B} T={T} L={L} wst={wst} hear_at={hear_at} rounds={rounds}", flush=True)
    print("gpu now:", _gpu_line(), flush=True)
    g = torch.Generator(device="cpu").manual_seed(seed)
    def rnd(*s, sc=1.0): return (torch.randn(*s, generator=g) * sc).to(dev)
    u0 = rnd(B, T, C, G, G, sc=0.5); params0 = []
    for l in range(L): params0 += [rnd(C, 27, sc=0.12), rnd(C, sc=0.05), rnd(2 * C, C, sc=0.25), rnd(2 * C, sc=0.05), rnd(C, N, sc=0.05)]
    wf, wh_ = rnd(B, T, C * G * G, sc=0.1), rnd(B, T, C * G * G, sc=0.1)
    pf.WST[0] = wst
    def one(v):
        label, impl, delta, flags = v; pf.IMPL[0] = impl; FAST[0] = flags
        if delta: DELTA[0] = delta
        u = u0.clone().requires_grad_(True); params = [q.clone().requires_grad_(True) for q in params0]
        torch.cuda.synchronize(); e0, e1, e2 = (torch.cuda.Event(enable_timing=True) for _ in range(3))
        e0.record(); feats, hear = pf.PipesCore.apply(u, G, 0.0, 0.05, "cuda", 1, True, hear_at, *params); e1.record()
        loss = (feats * wf).sum() + (hear * wh_).sum(); loss.backward(); e2.record(); torch.cuda.synchronize()
        return e0.elapsed_time(e1), e1.elapsed_time(e2), dict(feats=feats.detach(), hear=hear.detach(), du=u.grad.detach(), **{f"p{i}": q.grad.detach() for i, q in enumerate(params)})
    ref = None; alive = []
    try:
        for v in V:                                                     # warm-up round: compiles every variant, checks the numbers
            try:
                tf, tb, o = one(v); tf, tb, o = one(v)
                if ref is None: ref = o
                names = ["feats", "hear", "du"] + [f"p{i}" for i in range(len(params0))]
                rel = {k: float((o[k] - ref[k]).abs().max() / (ref[k].abs().max() + 1e-12)) for k in names}; wk = max(rel, key=rel.get)
                print(f"{v[0]:24s} numbers vs v2: feats {rel['feats']:.1e} hear {rel['hear']:.1e} du {rel['du']:.1e} parameter gradients {max(x for k, x in rel.items() if k.startswith('p')):.1e} (worst {wk})", flush=True); alive.append(v)
            except Exception as e: print(f"{v[0]}: FAILED {str(e)[:400]}", flush=True)
        times = {v[0]: [] for v in alive}; clocks = []
        if heat > 0:
            t_h = time.time(); ref_v = [v for v in alive if v[1] == 2] or alive[:1]
            while time.time() - t_h < heat: one(ref_v[0])
            print(f"heat-soak {time.time() - t_h:.0f} s done; gpu now: {_gpu_line()}", flush=True)
        for r in range(rounds):
            if r % 5 == 0: clocks.append(_gpu_line().split(",")[:2])          # nvidia-smi leaves the GPU idle for a moment: not every round
            order = alive[r % len(alive):] + alive[:r % len(alive)]; rt = {}
            for v in order:
                try: tf, tb, _ = one(v); rt[v[0]] = (tf, tb)
                except Exception as e: print(f"{v[0]} round {r}: FAILED {str(e)[:200]}", flush=True)
            for k, tt in rt.items(): times[k].append(tt)
            if "v2 production" in rt: times.setdefault("_ref", []).append(rt["v2 production"])
        import statistics as st
        print("clocks at the start of each round (C, MHz):", ", ".join(f"{c[0].strip()}/{c[1].strip().split()[0]}" for c in clocks), flush=True)
        r2 = times.get("_ref", [])
        for v in alive:
            ts = times[v[0]]
            if not ts: continue
            fw, bw = [t[0] for t in ts], [t[1] for t in ts]; tot = [a + b for a, b in ts]
            pr = [(ts[i][0] + ts[i][1]) / (r2[i][0] + r2[i][1]) for i in range(min(len(ts), len(r2)))] if r2 else []
            pf_ = [ts[i][0] / r2[i][0] for i in range(min(len(ts), len(r2)))] if r2 else []; pb_ = [ts[i][1] / r2[i][1] for i in range(min(len(ts), len(r2)))] if r2 else []
            print(f"{v[0]:24s} forward best {min(fw):6.1f} med {st.median(fw):6.1f} ms | backward best {min(bw):6.1f} med {st.median(bw):6.1f} ms | total best {min(tot):6.1f} ms | time / v2 in the same round: total {st.median(pr) if pr else float('nan'):.3f} (forward {st.median(pf_) if pf_ else float('nan'):.3f}, backward {st.median(pb_) if pb_ else float('nan'):.3f})", flush=True)
    finally: pf.IMPL[0] = 2; FAST[0] = ""; pf.WST[0] = 1
    print("gpu after:", _gpu_line(), flush=True); print("PV4 DONE", flush=True)
