"""A faster training-time GRU for the speech area (replaces cuDNN's nn.GRU inside a training step on the GPU).

Why: with a 1024-unit speech area, cuDNN's GRU costs ~99 ms of a ~230 ms training step (forward 49 + backward 50): 512 time steps, each a 20 x 1024 x 3072 GEMM
that cuDNN runs as one big-tile cutlass kernel of ~80 us (a 128x128 tile grid of 24 tiles cannot fill 20 SMs), plus an elementwise kernel, plus split-K reductions.

How: ONE small kernel launch per time step.  A block owns 16 hidden units (all three gates of them) and the whole batch (<= 24 samples = 3 mma n-tiles); its 4 warps split the
reduction dimension K (each warp 1/4 of it) and use the TF32 tensor cores (mma.sync m16n8k8, fp32 accumulation, operands rounded to TF32 exactly like cuDNN's TF32 path); the partial sums are
added in shared memory and the same block finishes the GRU equations for its 16 units and stores h, and what the backward needs (r, z, n, gh_n).  The backward step is the same tiling
on W^T (dh_prev = dgh . W) plus the elementwise gate gradients for the block's 16 units; the weight gradients are ONE big matmul after the loop (dW_hh = dgh^T hprev).
The k index inside a TF32 fragment may be permuted as long as A and B agree: a lane loads 4 consecutive floats (a float4) and feeds two mma k8-steps with them - one 128-bit load per 2 mma.

Equations (PyTorch GRU, one layer, batch_first, h0 = 0):  gi = x W_ih^T + b_ih ;  gh = h W_hh^T + b_hh ;  r = s(gi_r + gh_r) ; z = s(gi_z + gh_z) ; n = tanh(gi_n + r * gh_n) ; h' = (1 - z) n + z h

Use: out = gru_fast.run(x (B,T,I) fp32, gru_module)   (training only; falls back to the caller's nn.GRU when it does not apply)
Test / timing: python stream.py grufast [H ...]
"""
import ctypes, os, time
import torch

CUDA_GRU = r'''
#ifndef KT
#define KT 4                 // warps per block = the K split
#endif
#ifndef UNR
#define UNR 2                // unrolling of the k loop
#endif
#ifndef PUNR
#define PUNR 1               // the same, persistent kernels (whose register budget is 128 per thread: 4 blocks per SM must be resident)
#endif
#define STR_(x) #x
#define XSTR_(x) STR_(x)
__device__ __forceinline__ unsigned tf32(float f) { unsigned u; asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(u) : "f"(f)); return u; }
__device__ __forceinline__ void mma(float* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)); }
__device__ __forceinline__ float sgm(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ unsigned bits(float f) { return __float_as_uint(f); }

// forward step t.  W (3H, H) is already rounded to TF32.  gi (B, T, 3H) contains b_ih.  out (B, T, H) = h_t.  sav (B, T, 4H) = r, z, n, gh_n
extern "C" __global__ void __launch_bounds__(32 * KT)
gru_fwd_step(const float* __restrict__ W, const float* __restrict__ bhh, const float* __restrict__ gi,
             float* __restrict__ out, float* __restrict__ sav, int B, int T, int H, int t)
{
    __shared__ float P[KT * 9 * 4 * 32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, gid = lane >> 2, tig = lane & 3;
    const int u0 = blockIdx.x * 16, Kw = H / KT, kb = warp * Kw;
    float acc[3][3][4];
    #pragma unroll
    for (int g = 0; g < 3; g++)
        #pragma unroll
        for (int n = 0; n < 3; n++)
            #pragma unroll
            for (int r = 0; r < 4; r++) acc[g][n][r] = 0.f;
#ifndef NOMM
    if (t > 0) {
        const float* ar[3][2];
        #pragma unroll
        for (int g = 0; g < 3; g++) { ar[g][0] = W + (size_t)(g * H + u0 + gid) * H + kb + 4 * tig; ar[g][1] = ar[g][0] + (size_t)8 * H; }
        const float* hp[3];
        #pragma unroll
        for (int n = 0; n < 3; n++) { const int b = n * 8 + gid; hp[n] = out + ((size_t)(b < B ? b : 0) * T + (t - 1)) * H + kb + 4 * tig; }
#ifdef PF
        float4 a[3][2], bv[3];
        #pragma unroll
        for (int g = 0; g < 3; g++) { a[g][0] = *(const float4*)(ar[g][0]); a[g][1] = *(const float4*)(ar[g][1]); }
        #pragma unroll
        for (int n = 0; n < 3; n++) { bv[n] = *(const float4*)(hp[n]); if (n * 8 + gid >= B) bv[n] = make_float4(0.f, 0.f, 0.f, 0.f); }
        for (int k = 0; k < Kw; k += 16) {
            float4 an[3][2], bn[3];
            const int kn = (k + 16 < Kw) ? k + 16 : k;                         // the last iteration reloads its own data (harmless)
            #pragma unroll
            for (int g = 0; g < 3; g++) { an[g][0] = *(const float4*)(ar[g][0] + kn); an[g][1] = *(const float4*)(ar[g][1] + kn); }
            #pragma unroll
            for (int n = 0; n < 3; n++) { bn[n] = *(const float4*)(hp[n] + kn); if (n * 8 + gid >= B) bn[n] = make_float4(0.f, 0.f, 0.f, 0.f); }
#else
        _Pragma(XSTR_(unroll UNR))
        for (int k = 0; k < Kw; k += 16) {
            float4 a[3][2], bv[3];
            #pragma unroll
            for (int g = 0; g < 3; g++) { a[g][0] = *(const float4*)(ar[g][0] + k); a[g][1] = *(const float4*)(ar[g][1] + k); }
            #pragma unroll
            for (int n = 0; n < 3; n++) { bv[n] = *(const float4*)(hp[n] + k); if (n * 8 + gid >= B) bv[n] = make_float4(0.f, 0.f, 0.f, 0.f); }
#endif
            unsigned bq[3][4];
            #pragma unroll
            for (int n = 0; n < 3; n++) { bq[n][0] = tf32(bv[n].x); bq[n][1] = tf32(bv[n].y); bq[n][2] = tf32(bv[n].z); bq[n][3] = tf32(bv[n].w); }
            #pragma unroll
            for (int g = 0; g < 3; g++)
                #pragma unroll
                for (int n = 0; n < 3; n++) {
                    mma(acc[g][n], bits(a[g][0].x), bits(a[g][1].x), bits(a[g][0].y), bits(a[g][1].y), bq[n][0], bq[n][1]);
                    mma(acc[g][n], bits(a[g][0].z), bits(a[g][1].z), bits(a[g][0].w), bits(a[g][1].w), bq[n][2], bq[n][3]);
                }
#ifdef PF
            #pragma unroll
            for (int g = 0; g < 3; g++) { a[g][0] = an[g][0]; a[g][1] = an[g][1]; }
            #pragma unroll
            for (int n = 0; n < 3; n++) bv[n] = bn[n];
#endif
        }
    }
#endif
    #pragma unroll
    for (int g = 0; g < 3; g++)
        #pragma unroll
        for (int n = 0; n < 3; n++)
            #pragma unroll
            for (int r = 0; r < 4; r++) P[(((warp * 3 + g) * 3 + n) * 4 + r) * 32 + lane] = acc[g][n][r];
    __syncthreads();
#ifdef NOEPI
    if (threadIdx.x == 0) out[((size_t)0 * T + t) * H + u0] = P[0];
    return;
#endif
    for (int p = threadIdx.x; p < 16 * 24; p += 32 * KT) {
        const int n = p % 24, m = p / 24;
        if (n >= B) continue;
        const int gm = m & 7, half = m >> 3, nt = n >> 3, col = n & 7, tg = col >> 1, wh = col & 1;
        const int reg = half * 2 + wh, l = gm * 4 + tg;
        float s[3];
        #pragma unroll
        for (int g = 0; g < 3; g++) {
            float v = 0.f;
            #pragma unroll
            for (int w = 0; w < KT; w++) v += P[(((w * 3 + g) * 3 + nt) * 4 + reg) * 32 + l];
            s[g] = v;
        }
        const int u = u0 + m, b = n;
        const float* gp = gi + ((size_t)b * T + t) * 3 * H;
        const float ghr = s[0] + bhh[u], ghz = s[1] + bhh[H + u], ghn = s[2] + bhh[2 * H + u];
        const float r = sgm(gp[u] + ghr), z = sgm(gp[H + u] + ghz), nn = tanhf(gp[2 * H + u] + r * ghn);
        const float hprev = (t > 0) ? out[((size_t)b * T + (t - 1)) * H + u] : 0.f;
        const float h = (1.f - z) * nn + z * hprev;
        out[((size_t)b * T + t) * H + u] = h;
        float* sp = sav + ((size_t)b * T + t) * 4 * H;
        sp[u] = r; sp[H + u] = z; sp[2 * H + u] = nn; sp[3 * H + u] = ghn;
    }
}

// backward step tau: G_tau = dout_tau + z_(tau+1) G_(tau+1) + dgh_(tau+1) . W ; then the gate gradients of step tau.  WT (H, 3H) = W^T rounded to TF32.
extern "C" __global__ void __launch_bounds__(32 * KT)
gru_bwd_step(const float* __restrict__ WT, const float* __restrict__ sav, const float* __restrict__ out, const float* __restrict__ dout,
             float* __restrict__ Gall, float* __restrict__ dgh, float* __restrict__ dgi, int B, int T, int H, int tau)
{
    __shared__ float P[KT * 3 * 4 * 32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, gid = lane >> 2, tig = lane & 3;
    const int u0 = blockIdx.x * 16, K3 = 3 * H, Kw = K3 / KT, kb = warp * Kw;
    float acc[3][4];
    #pragma unroll
    for (int n = 0; n < 3; n++)
        #pragma unroll
        for (int r = 0; r < 4; r++) acc[n][r] = 0.f;
    if (tau < T - 1) {
        const float* a0p = WT + (size_t)(u0 + gid) * K3 + kb + 4 * tig;
        const float* a1p = a0p + (size_t)8 * K3;
        const float* bp[3];
        #pragma unroll
        for (int n = 0; n < 3; n++) { const int b = n * 8 + gid; bp[n] = dgh + ((size_t)(b < B ? b : 0) * T + (tau + 1)) * K3 + kb + 4 * tig; }
        _Pragma(XSTR_(unroll UNR))
        for (int k = 0; k < Kw; k += 16) {
            const float4 a0 = *(const float4*)(a0p + k), a1 = *(const float4*)(a1p + k);
            float4 bv[3];
            #pragma unroll
            for (int n = 0; n < 3; n++) { bv[n] = *(const float4*)(bp[n] + k); if (n * 8 + gid >= B) bv[n] = make_float4(0.f, 0.f, 0.f, 0.f); }
            #pragma unroll
            for (int n = 0; n < 3; n++) {
                mma(acc[n], bits(a0.x), bits(a1.x), bits(a0.y), bits(a1.y), tf32(bv[n].x), tf32(bv[n].y));
                mma(acc[n], bits(a0.z), bits(a1.z), bits(a0.w), bits(a1.w), tf32(bv[n].z), tf32(bv[n].w));
            }
        }
    }
    #pragma unroll
    for (int n = 0; n < 3; n++)
        #pragma unroll
        for (int r = 0; r < 4; r++) P[((warp * 3 + n) * 4 + r) * 32 + lane] = acc[n][r];
    __syncthreads();
    for (int p = threadIdx.x; p < 16 * 24; p += 32 * KT) {
        const int n = p % 24, m = p / 24;
        if (n >= B) continue;
        const int gm = m & 7, half = m >> 3, nt = n >> 3, col = n & 7, tg = col >> 1, wh = col & 1;
        const int reg = half * 2 + wh, l = gm * 4 + tg;
        const int k = u0 + m, b = n;
        float Pv = 0.f;
        if (tau < T - 1) {
            #pragma unroll
            for (int w = 0; w < KT; w++) Pv += P[((w * 3 + nt) * 4 + reg) * 32 + l];
            Pv += sav[((size_t)b * T + (tau + 1)) * 4 * H + H + k] * Gall[((size_t)b * T + (tau + 1)) * H + k];
        }
        const float G = dout[((size_t)b * T + tau) * H + k] + Pv;
        Gall[((size_t)b * T + tau) * H + k] = G;
        const float* sp = sav + ((size_t)b * T + tau) * 4 * H;
        const float r = sp[k], z = sp[H + k], nn = sp[2 * H + k], ghn = sp[3 * H + k];
        const float hp = (tau > 0) ? out[((size_t)b * T + (tau - 1)) * H + k] : 0.f;
        const float dn = G * (1.f - z), dz = G * (hp - nn);
        const float dpn = dn * (1.f - nn * nn), dpz = dz * z * (1.f - z), dpr = dpn * ghn * r * (1.f - r);
        float* gip = dgi + ((size_t)b * T + tau) * K3; float* ghp = dgh + ((size_t)b * T + tau) * K3;
        gip[k] = dpr; gip[H + k] = dpz; gip[2 * H + k] = dpn;
        ghp[k] = dpr; ghp[H + k] = dpz; ghp[2 * H + k] = dpn * r;
    }
}

// ------------------------------------------------------------------------------------------------ persistent versions: ONE launch for all T steps
// All blocks stay resident (<= 4 per SM) and meet at a grid-wide barrier (a counter in global memory) after every step; what does not depend on h (gi, saved activations, W) is loaded before the barrier.
#define NJ ((384 + 32 * KT - 1) / (32 * KT))
__device__ __forceinline__ float4 ldcg4(const float* p) { return __ldcg((const float4*)p); }
__device__ __forceinline__ void gbar_wait(unsigned* bar, unsigned target)
{
    if (threadIdx.x == 0) {
        unsigned v = 0; int n = 0;
        while (true) {
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(bar) : "memory");
            if (v >= target) break;
            if (++n > 1000000) { ((volatile unsigned*)bar)[1] = 1u; break; }          // a barrier that never completes (not all blocks resident): flag and go on rather than hang
        }
    }
    __syncthreads();
}
__device__ __forceinline__ void gbar_arrive(unsigned* bar)
{
    __syncthreads();
    if (threadIdx.x == 0) { __threadfence(); atomicAdd(bar, 1u); }
}

#ifdef PROF
#define PINIT long long pl_ = clock64(), pc_[5] = {0, 0, 0, 0, 0};
#define PT(i) if (threadIdx.x == 0 && blockIdx.x == 3) { long long c_ = clock64(); pc_[i] += c_ - pl_; pl_ = c_; }
#define PEND if (threadIdx.x == 0 && blockIdx.x == 3) { unsigned long long* q_ = (unsigned long long*)(bar + 8); for (int i_ = 0; i_ < 5; i_++) q_[i_] = pc_[i_]; }
#else
#define PINIT
#define PT(i)
#define PEND
#endif
struct El { int b, u, pi; };                       // the batch row b (-1: none), unit u and the position pi of this thread's j-th output in the partial-sum array
__device__ __forceinline__ El elem(int j, int u0, int B)
{
    const int p = threadIdx.x + j * 32 * KT, n = p / 16, m = p % 16;               // unit fastest: a warp stores 2 rows x 16 consecutive floats
    const int gm = m & 7, half = m >> 3, nt = n >> 3, col = n & 7, tg = col >> 1, wh = col & 1;
    El e; e.b = ((p < 384) && (n < B)) ? n : -1; e.u = u0 + m; e.pi = (nt * 4 + (half * 2 + wh)) * 32 + gm * 4 + tg; return e;
}

extern "C" __global__ void __launch_bounds__(32 * KT, 4)
gru_fwd_all(const float* __restrict__ W, const float* __restrict__ bhh, const float* __restrict__ gi,
            float* out, float* sav, unsigned* bar, int B, int T, int H)
{
    __shared__ float P[KT * 9 * 4 * 32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, gid = lane >> 2, tig = lane & 3;
    const int u0 = blockIdx.x * 16, Kw = H / KT, kb = warp * Kw, nb = gridDim.x;
    PINIT
    float eh[NJ];
    #pragma unroll
    for (int j = 0; j < NJ; j++) eh[j] = 0.f;
    const float* ar[3][2];
    #pragma unroll
    for (int g = 0; g < 3; g++) { ar[g][0] = W + (size_t)(g * H + u0 + gid) * H + kb + 4 * tig; ar[g][1] = ar[g][0] + (size_t)8 * H; }
    for (int t = 0; t < T; t++) {
        float gR[NJ], gZ[NJ], gN[NJ], bN[NJ];                                  // what does not depend on h: loaded before the barrier (gR, gZ include b_hh)
        #pragma unroll
        for (int j = 0; j < NJ; j++) {
            const El e = elem(j, u0, B);
            if (e.b >= 0) { const float* gp = gi + ((size_t)e.b * T + t) * 3 * H; gR[j] = gp[e.u] + bhh[e.u]; gZ[j] = gp[H + e.u] + bhh[H + e.u]; gN[j] = gp[2 * H + e.u]; bN[j] = bhh[2 * H + e.u]; }
        }
        PT(0)
        float acc[3][3][4];
        #pragma unroll
        for (int g = 0; g < 3; g++)
            #pragma unroll
            for (int n = 0; n < 3; n++)
                #pragma unroll
                for (int r = 0; r < 4; r++) acc[g][n][r] = 0.f;
        if (t > 0) {
            gbar_wait(bar, (unsigned)t * nb);
            PT(1)
            const float* hp[3];
            #pragma unroll
            for (int n = 0; n < 3; n++) { const int b = n * 8 + gid; hp[n] = out + ((size_t)(b < B ? b : 0) * T + (t - 1)) * H + kb + 4 * tig; }
            _Pragma(XSTR_(unroll PUNR))
            for (int k = 0; k < Kw; k += 16) {
                float4 a[3][2], bv[3];
                #pragma unroll
                for (int g = 0; g < 3; g++) { a[g][0] = __ldg((const float4*)(ar[g][0] + k)); a[g][1] = __ldg((const float4*)(ar[g][1] + k)); }
                #pragma unroll
                for (int n = 0; n < 3; n++) { bv[n] = ldcg4(hp[n] + k); if (n * 8 + gid >= B) bv[n] = make_float4(0.f, 0.f, 0.f, 0.f); }
                unsigned bq[3][4];
                #pragma unroll
                for (int n = 0; n < 3; n++) { bq[n][0] = tf32(bv[n].x); bq[n][1] = tf32(bv[n].y); bq[n][2] = tf32(bv[n].z); bq[n][3] = tf32(bv[n].w); }
                #pragma unroll
                for (int g = 0; g < 3; g++)
                    #pragma unroll
                    for (int n = 0; n < 3; n++) {
                        mma(acc[g][n], bits(a[g][0].x), bits(a[g][1].x), bits(a[g][0].y), bits(a[g][1].y), bq[n][0], bq[n][1]);
                        mma(acc[g][n], bits(a[g][0].z), bits(a[g][1].z), bits(a[g][0].w), bits(a[g][1].w), bq[n][2], bq[n][3]);
                    }
            }
        }
        #pragma unroll
        for (int g = 0; g < 3; g++)
            #pragma unroll
            for (int n = 0; n < 3; n++)
                #pragma unroll
                for (int r = 0; r < 4; r++) P[(((warp * 3 + g) * 3 + n) * 4 + r) * 32 + lane] = acc[g][n][r];
        __syncthreads();
        PT(2)
        #pragma unroll
        for (int j = 0; j < NJ; j++) {
            const El e = elem(j, u0, B);
            if (e.b < 0) continue;
            float s[3];
            #pragma unroll
            for (int g = 0; g < 3; g++) {
                float v = 0.f;
                #pragma unroll
                for (int w = 0; w < KT; w++) v += P[w * 1152 + g * 384 + e.pi];
                s[g] = v;
            }
            const int u = e.u, b = e.b;
            const float r = sgm(gR[j] + s[0]), z = sgm(gZ[j] + s[1]), ghn = s[2] + bN[j], nn = tanhf(gN[j] + r * ghn);
            const float h = (1.f - z) * nn + z * eh[j];
            eh[j] = h;
            out[((size_t)b * T + t) * H + u] = h;
            float* sp = sav + ((size_t)b * T + t) * 4 * H;
            sp[u] = r; sp[H + u] = z; sp[2 * H + u] = nn; sp[3 * H + u] = ghn;
        }
        PT(3)
        gbar_arrive(bar);
        PT(4)
    }
    PEND
}

extern "C" __global__ void __launch_bounds__(32 * KT, 4)
gru_bwd_all(const float* __restrict__ WT, const float* __restrict__ sav, const float* __restrict__ out, const float* __restrict__ dout,
            float* dgh, float* dgi, unsigned* bar, int B, int T, int H)
{
    __shared__ float P[KT * 3 * 4 * 32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, gid = lane >> 2, tig = lane & 3;
    const int u0 = blockIdx.x * 16, K3 = 3 * H, Kw = K3 / KT, kb = warp * Kw, nb = gridDim.x;
    PINIT
    float Gn[NJ], zn[NJ];
    #pragma unroll
    for (int j = 0; j < NJ; j++) { Gn[j] = 0.f; zn[j] = 0.f; }
    const float* a0p = WT + (size_t)(u0 + gid) * K3 + kb + 4 * tig;
    const float* a1p = a0p + (size_t)8 * K3;
    for (int s = 0; s < T; s++) {
        const int tau = T - 1 - s;
        float rr[NJ], zz[NJ], nv[NJ], gg[NJ], hh[NJ], dd[NJ];
        #pragma unroll
        for (int j = 0; j < NJ; j++) {
            const El e = elem(j, u0, B);
            if (e.b >= 0) {
                const float* sp = sav + ((size_t)e.b * T + tau) * 4 * H;
                rr[j] = sp[e.u]; zz[j] = sp[H + e.u]; nv[j] = sp[2 * H + e.u]; gg[j] = sp[3 * H + e.u];
                hh[j] = (tau > 0) ? out[((size_t)e.b * T + (tau - 1)) * H + e.u] : 0.f;
                dd[j] = dout[((size_t)e.b * T + tau) * H + e.u];
            }
        }
        PT(0)
        float acc[3][4];
        #pragma unroll
        for (int n = 0; n < 3; n++)
            #pragma unroll
            for (int r = 0; r < 4; r++) acc[n][r] = 0.f;
        if (s > 0) {
            gbar_wait(bar, (unsigned)s * nb);
            PT(1)
            const float* bp[3];
            #pragma unroll
            for (int n = 0; n < 3; n++) { const int b = n * 8 + gid; bp[n] = dgh + ((size_t)(b < B ? b : 0) * T + (tau + 1)) * K3 + kb + 4 * tig; }
            _Pragma(XSTR_(unroll PUNR))
            for (int k = 0; k < Kw; k += 16) {
                const float4 a0 = __ldg((const float4*)(a0p + k)), a1 = __ldg((const float4*)(a1p + k));
                float4 bv[3];
                #pragma unroll
                for (int n = 0; n < 3; n++) { bv[n] = ldcg4(bp[n] + k); if (n * 8 + gid >= B) bv[n] = make_float4(0.f, 0.f, 0.f, 0.f); }
                #pragma unroll
                for (int n = 0; n < 3; n++) {
                    mma(acc[n], bits(a0.x), bits(a1.x), bits(a0.y), bits(a1.y), tf32(bv[n].x), tf32(bv[n].y));
                    mma(acc[n], bits(a0.z), bits(a1.z), bits(a0.w), bits(a1.w), tf32(bv[n].z), tf32(bv[n].w));
                }
            }
        }
        #pragma unroll
        for (int n = 0; n < 3; n++)
            #pragma unroll
            for (int r = 0; r < 4; r++) P[((warp * 3 + n) * 4 + r) * 32 + lane] = acc[n][r];
        __syncthreads();
        PT(2)
        #pragma unroll
        for (int j = 0; j < NJ; j++) {
            const El e = elem(j, u0, B);
            if (e.b < 0) continue;
            float Pv = 0.f;
            if (s > 0) {
                #pragma unroll
                for (int w = 0; w < KT; w++) Pv += P[w * 384 + e.pi];
                Pv += zn[j] * Gn[j];
            }
            const float G = dd[j] + Pv, r = rr[j], z = zz[j], nn = nv[j];
            const float dn = G * (1.f - z), dz = G * (hh[j] - nn);
            const float dpn = dn * (1.f - nn * nn), dpz = dz * z * (1.f - z), dpr = dpn * gg[j] * r * (1.f - r);
            const int b = e.b, k = e.u;
            float* gip = dgi + ((size_t)b * T + tau) * K3; float* ghp = dgh + ((size_t)b * T + tau) * K3;
            gip[k] = dpr; gip[H + k] = dpz; gip[2 * H + k] = dpn;
            ghp[k] = dpr; ghp[H + k] = dpz; ghp[2 * H + k] = dpn * r;
            Gn[j] = G; zn[j] = z;
        }
        PT(3)
        gbar_arrive(bar);
        PT(4)
    }
    PEND
}

// ---- 16-bit operands: W and h (forward) / W^T and dgh (backward) are fp16 (or bf16) for the tensor cores, accumulation fp32, h / G / the saved activations stay fp32.
// Half the bytes through the L2 and half the mma instructions (m16n8k16).  A lane loads 8 consecutive 16-bit values (one 128-bit load) and feeds two k16 steps: the k order inside the fragment is free as long as A and B agree.
__device__ __forceinline__ unsigned short f2h(float x) { unsigned short r; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(r) : "f"(x)); return r; }
__device__ __forceinline__ unsigned short f2b(float x) { unsigned short r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x)); return r; }
__device__ __forceinline__ void mmah(float* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)); }
__device__ __forceinline__ void mmab(float* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)); }
__device__ __forceinline__ uint4 ldg4u(const void* p) { return __ldg((const uint4*)p); }
__device__ __forceinline__ uint4 ldcg4u(const void* p) { return __ldcg((const uint4*)p); }

// forward, persistent.  W16 (3H, H) fp16.  hb (2, B, H) fp16: h_t of step t lives in slot t&1.  gi contains b_ih.
extern "C" __global__ void __launch_bounds__(32 * KT, 4)
gru_fwd16(const unsigned short* __restrict__ W16, const float* __restrict__ bhh, const float* __restrict__ gi,
          float* out, float* sav, unsigned short* hb, unsigned* bar, int B, int T, int H)
{
    __shared__ float P[KT * 9 * 4 * 32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, gid = lane >> 2, tig = lane & 3;
    const int u0 = blockIdx.x * 16, Kw = H / KT, kb = warp * Kw, nb = gridDim.x;
    PINIT
    float eh[NJ];
    #pragma unroll
    for (int j = 0; j < NJ; j++) eh[j] = 0.f;
    const unsigned short* ar[3][2];
    #pragma unroll
    for (int g = 0; g < 3; g++) { ar[g][0] = W16 + (size_t)(g * H + u0 + gid) * H + kb + 8 * tig; ar[g][1] = ar[g][0] + (size_t)8 * H; }
    for (int t = 0; t < T; t++) {
        float gR[NJ], gZ[NJ], gN[NJ], bN[NJ];
        #pragma unroll
        for (int j = 0; j < NJ; j++) {
            const El e = elem(j, u0, B);
            if (e.b >= 0) { const float* gp = gi + ((size_t)e.b * T + t) * 3 * H; gR[j] = gp[e.u] + bhh[e.u]; gZ[j] = gp[H + e.u] + bhh[H + e.u]; gN[j] = gp[2 * H + e.u]; bN[j] = bhh[2 * H + e.u]; }
        }
        PT(0)
        float acc[3][3][4];
        #pragma unroll
        for (int g = 0; g < 3; g++)
            #pragma unroll
            for (int n = 0; n < 3; n++)
                #pragma unroll
                for (int r = 0; r < 4; r++) acc[g][n][r] = 0.f;
        if (t > 0) {
            gbar_wait(bar, (unsigned)t * nb);
            PT(1)
            const unsigned short* hp[3];
            #pragma unroll
#ifdef FULL
            for (int n = 0; n < 3; n++) { const int b = n * 8 + gid; hp[n] = hb + ((size_t)t * B + (b < B ? b : 0)) * H + kb + 8 * tig; }
#else
            for (int n = 0; n < 3; n++) { const int b = n * 8 + gid; hp[n] = hb + ((size_t)((t - 1) & 1) * B + (b < B ? b : 0)) * H + kb + 8 * tig; }
#endif
            _Pragma(XSTR_(unroll PUNR))
            for (int k = 0; k < Kw; k += 32) {
                uint4 a[3][2], bq[3];
                #pragma unroll
                for (int g = 0; g < 3; g++) { a[g][0] = ldg4u(ar[g][0] + k); a[g][1] = ldg4u(ar[g][1] + k); }
                #pragma unroll
                for (int n = 0; n < 3; n++) { bq[n] = ldcg4u(hp[n] + k); if (n * 8 + gid >= B) bq[n] = make_uint4(0u, 0u, 0u, 0u); }
                #pragma unroll
                for (int g = 0; g < 3; g++)
                    #pragma unroll
                    for (int n = 0; n < 3; n++) {
                        mmah(acc[g][n], a[g][0].x, a[g][1].x, a[g][0].y, a[g][1].y, bq[n].x, bq[n].y);
                        mmah(acc[g][n], a[g][0].z, a[g][1].z, a[g][0].w, a[g][1].w, bq[n].z, bq[n].w);
                    }
            }
        }
        #pragma unroll
        for (int g = 0; g < 3; g++)
            #pragma unroll
            for (int n = 0; n < 3; n++)
                #pragma unroll
                for (int r = 0; r < 4; r++) P[(((warp * 3 + g) * 3 + n) * 4 + r) * 32 + lane] = acc[g][n][r];
        __syncthreads();
        PT(2)
        #pragma unroll
        for (int j = 0; j < NJ; j++) {
            const El e = elem(j, u0, B);
            if (e.b < 0) continue;
            float s[3];
            #pragma unroll
            for (int g = 0; g < 3; g++) {
                float v = 0.f;
                #pragma unroll
                for (int w = 0; w < KT; w++) v += P[w * 1152 + g * 384 + e.pi];
                s[g] = v;
            }
            const int u = e.u, b = e.b;
            const float r = sgm(gR[j] + s[0]), z = sgm(gZ[j] + s[1]), ghn = s[2] + bN[j], nn = tanhf(gN[j] + r * ghn);
            const float h = (1.f - z) * nn + z * eh[j];
            eh[j] = h;
            out[((size_t)b * T + t) * H + u] = h;
#ifdef FULL
            hb[((size_t)(t + 1) * B + b) * H + u] = f2h(h);
#else
            hb[((size_t)(t & 1) * B + b) * H + u] = f2h(h);
#endif
            float* sp = sav + ((size_t)b * T + t) * 4 * H;
            sp[u] = r; sp[H + u] = z; sp[2 * H + u] = nn; sp[3 * H + u] = ghn;
        }
        PT(3)
        gbar_arrive(bar);
        PT(4)
    }
    PEND
}

// backward, persistent.  WT16 (H, 3H) = W^T in 16 bits; gb (2, B, 3H) = dgh_tau * S in 16 bits (slot tau&1).  S: a power of two chosen so that the largest |dgh| * S stays far below the fp16 maximum (bf16: S = 1).
extern "C" __global__ void __launch_bounds__(32 * KT, 4)
gru_bwd16(const unsigned short* __restrict__ WT16, const float* __restrict__ sav, const float* __restrict__ out, const float* __restrict__ dout,
          float* dgh, float* dgi, unsigned short* gb, const float* __restrict__ Sp, unsigned* bar, int B, int T, int H)
{
    __shared__ float P[KT * 3 * 4 * 32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, gid = lane >> 2, tig = lane & 3;
    const int u0 = blockIdx.x * 16, K3 = 3 * H, Kw = K3 / KT, kb = warp * Kw, nb = gridDim.x;
    const float S = Sp[0], invS = 1.0f / S;
    PINIT
    float Gn[NJ], zn[NJ];
    #pragma unroll
    for (int j = 0; j < NJ; j++) { Gn[j] = 0.f; zn[j] = 0.f; }
    const unsigned short* a0p = WT16 + (size_t)(u0 + gid) * K3 + kb + 8 * tig;
    const unsigned short* a1p = a0p + (size_t)8 * K3;
    for (int s = 0; s < T; s++) {
        const int tau = T - 1 - s;
        float rr[NJ], zz[NJ], nv[NJ], gg[NJ], hh[NJ], dd[NJ];
        #pragma unroll
        for (int j = 0; j < NJ; j++) {
            const El e = elem(j, u0, B);
            if (e.b >= 0) {
                const float* sp = sav + ((size_t)e.b * T + tau) * 4 * H;
                rr[j] = sp[e.u]; zz[j] = sp[H + e.u]; nv[j] = sp[2 * H + e.u]; gg[j] = sp[3 * H + e.u];
                hh[j] = (tau > 0) ? out[((size_t)e.b * T + (tau - 1)) * H + e.u] : 0.f;
                dd[j] = dout[((size_t)e.b * T + tau) * H + e.u];
            }
        }
        PT(0)
        float acc[3][4];
        #pragma unroll
        for (int n = 0; n < 3; n++)
            #pragma unroll
            for (int r = 0; r < 4; r++) acc[n][r] = 0.f;
        if (s > 0) {
            gbar_wait(bar, (unsigned)s * nb);
            PT(1)
            const unsigned short* bp[3];
            #pragma unroll
#ifdef FULL
            for (int n = 0; n < 3; n++) { const int b = n * 8 + gid; bp[n] = gb + ((size_t)(tau + 1) * B + (b < B ? b : 0)) * K3 + kb + 8 * tig; }
#else
            for (int n = 0; n < 3; n++) { const int b = n * 8 + gid; bp[n] = gb + ((size_t)((tau + 1) & 1) * B + (b < B ? b : 0)) * K3 + kb + 8 * tig; }
#endif
            _Pragma(XSTR_(unroll PUNR))
            for (int k = 0; k < Kw; k += 32) {
                const uint4 a0 = ldg4u(a0p + k), a1 = ldg4u(a1p + k);
                uint4 bq[3];
                #pragma unroll
                for (int n = 0; n < 3; n++) { bq[n] = ldcg4u(bp[n] + k); if (n * 8 + gid >= B) bq[n] = make_uint4(0u, 0u, 0u, 0u); }
                #pragma unroll
                for (int n = 0; n < 3; n++) {
#ifdef BWBF
                    mmab(acc[n], a0.x, a1.x, a0.y, a1.y, bq[n].x, bq[n].y);
                    mmab(acc[n], a0.z, a1.z, a0.w, a1.w, bq[n].z, bq[n].w);
#else
                    mmah(acc[n], a0.x, a1.x, a0.y, a1.y, bq[n].x, bq[n].y);
                    mmah(acc[n], a0.z, a1.z, a0.w, a1.w, bq[n].z, bq[n].w);
#endif
                }
            }
        }
        #pragma unroll
        for (int n = 0; n < 3; n++)
            #pragma unroll
            for (int r = 0; r < 4; r++) P[((warp * 3 + n) * 4 + r) * 32 + lane] = acc[n][r];
        __syncthreads();
        PT(2)
        #pragma unroll
        for (int j = 0; j < NJ; j++) {
            const El e = elem(j, u0, B);
            if (e.b < 0) continue;
            float Pv = 0.f;
            if (s > 0) {
                #pragma unroll
                for (int w = 0; w < KT; w++) Pv += P[w * 384 + e.pi];
                Pv = Pv * invS + zn[j] * Gn[j];
            }
            const float G = dd[j] + Pv, r = rr[j], z = zz[j], nn = nv[j];
            const float dn = G * (1.f - z), dz = G * (hh[j] - nn);
            const float dpn = dn * (1.f - nn * nn), dpz = dz * z * (1.f - z), dpr = dpn * gg[j] * r * (1.f - r), dpnr = dpn * r;
            const int b = e.b, k = e.u;
#ifdef FULL
            unsigned short* gi16 = (unsigned short*)dgi + ((size_t)tau * B + b) * K3;                   // dgi * S in fp16, (T, B, 3H): operand of the weight / input gradient matmuls
            gi16[k] = f2h(dpr * S); gi16[H + k] = f2h(dpz * S); gi16[2 * H + k] = f2h(dpn * S);
            unsigned short* gq = gb + ((size_t)tau * B + b) * K3;                                       // dgh * S in fp16, (T, B, 3H): the recurrence's operand and the matmuls'
#else
            float* gip = dgi + ((size_t)b * T + tau) * K3; float* ghp = dgh + ((size_t)b * T + tau) * K3;
            gip[k] = dpr; gip[H + k] = dpz; gip[2 * H + k] = dpn;
            ghp[k] = dpr; ghp[H + k] = dpz; ghp[2 * H + k] = dpnr;
            unsigned short* gq = gb + ((size_t)(tau & 1) * B + b) * K3;
#endif
#ifdef BWBF
            gq[k] = f2b(dpr); gq[H + k] = f2b(dpz); gq[2 * H + k] = f2b(dpnr);
#else
            gq[k] = f2h(dpr * S); gq[H + k] = f2h(dpz * S); gq[2 * H + k] = f2h(dpnr * S);
            if (fabsf(dpr * S) > 60000.f || fabsf(dpz * S) > 60000.f || fabsf(dpnr * S) > 60000.f) ((volatile unsigned*)bar)[2] = 1u;      // overflow flag
#endif
            Gn[j] = G; zn[j] = z;
        }
        PT(3)
        gbar_arrive(bar);
        PT(4)
    }
    PEND
}
'''

_MOD = {}
_PERS = {}
PERSIST = True            # one launch per direction (grid barrier between the steps); False = one launch per step
TIMING = None            # a list: CUDA-event pairs around the kernel launches are collected (report() prints them) - for timing inside a real training step
MODE = "fp16"             # recurrent matmuls: "tf32" | "fp16" (W, h and dgh in fp16) | "mix" (forward fp16, backward bf16)


def _load(defs=""):
    """defs: e.g. "KT 8;PF" -> #define lines in front of the source (kernel variants for the micro-benchmark); the production kernels use defs = ''"""
    if defs in _MOD: return _MOD[defs]
    import ca_persistent as cap
    torch.cuda.init(); torch.zeros(1, device="cuda")
    maj, mnr = torch.cuda.get_device_capability()
    pre = "".join(f"#define {d}" + chr(10) for d in defs.split(";") if d)
    cub, log = cap.compile_cubin(f"sm_{maj}{mnr}", pre + CUDA_GRU)
    cu = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")
    mod = ctypes.c_void_p(); r = cu.cuModuleLoadData(ctypes.byref(mod), cub)
    if r: raise RuntimeError(f"cuModuleLoadData failed: {r}")
    fns = []
    for name in ("gru_fwd_step", "gru_bwd_step", "gru_fwd_all", "gru_bwd_all", "gru_fwd16", "gru_bwd16"):
        f = ctypes.c_void_p(); r = cu.cuModuleGetFunction(ctypes.byref(f), mod, name.encode())
        if r: raise RuntimeError(f"cuModuleGetFunction {name}: {r}")
        fns.append(f)
    _MOD[defs] = (fns[0], fns[1], cu, mod); _PERS[defs] = (fns[2], fns[3], fns[4], fns[5])
    return _MOD[defs]


def _pers(defs=""):
    """the persistent (one launch for all steps) forward and backward kernels"""
    _load(defs); return _PERS[defs][:2]


def _pers16(defs=""):
    _load(defs); return _PERS[defs][2:]


class _One:
    """one launch of a persistent kernel; tries the cooperative launch (the driver then guarantees that all blocks are resident or refuses) and falls back to a plain launch"""
    coop = None

    def __init__(self, cu, fn, blocks, args, threads=128):
        self.cu, self.fn, self.blocks, self.threads, self.hold = cu, fn, blocks, threads, []
        for a in args:
            if torch.is_tensor(a): self.hold.append(ctypes.c_void_p(a.data_ptr()))
            else: self.hold.append(ctypes.c_int(int(a)))
        self.ptrs = (ctypes.c_void_p * len(self.hold))(*[ctypes.cast(ctypes.byref(h), ctypes.c_void_p) for h in self.hold])

    def run(self, stream):
        if _One.coop is None:
            v = ctypes.c_int(0); self.cu.cuDeviceGetAttribute(ctypes.byref(v), 95, 0); _One.coop = bool(v.value)       # CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH
        if _One.coop:
            r = self.cu.cuLaunchCooperativeKernel(self.fn, self.blocks, 1, 1, self.threads, 1, 1, 0, stream, self.ptrs)
            if r == 0: return
            raise RuntimeError(f"cuLaunchCooperativeKernel failed: {r}")
        r = self.cu.cuLaunchKernel(self.fn, self.blocks, 1, 1, self.threads, 1, 1, 0, stream, self.ptrs, None)
        if r: raise RuntimeError(f"cuLaunchKernel failed: {r}")


class _Steps:
    """one kernel's argument array built once; the step number is a ctypes int that the loop changes"""
    def __init__(self, cu, fn, blocks, args, step_arg, threads=128):
        self.cu, self.fn, self.blocks, self.args, self.threads = cu, fn, blocks, args, threads
        self.hold = []
        for a in args:
            if torch.is_tensor(a): self.hold.append(ctypes.c_void_p(a.data_ptr()))
            elif isinstance(a, ctypes.c_int): self.hold.append(a)
            else: self.hold.append(ctypes.c_int(int(a)))
        self.ptrs = (ctypes.c_void_p * len(self.hold))(*[ctypes.cast(ctypes.byref(h), ctypes.c_void_p) for h in self.hold])
        self.step = step_arg

    def run(self, order, stream):
        for t in order:
            self.step.value = t
            r = self.cu.cuLaunchKernel(self.fn, self.blocks, 1, 1, self.threads, 1, 1, 0, stream, self.ptrs, None)
            if r: raise RuntimeError(f"cuLaunchKernel failed: {r}")


class _tf32:
    """TF32 matmuls inside the block (what cuDNN's own GRU does), the caller's setting restored afterwards"""
    def __enter__(self): self.old = torch.backends.cuda.matmul.allow_tf32; torch.backends.cuda.matmul.allow_tf32 = True
    def __exit__(self, *a): torch.backends.cuda.matmul.allow_tf32 = self.old


def tf32_round(w):
    """round fp32 to the nearest TF32 value (10-bit mantissa), ties to even - what cuBLAS / cutlass do before the tensor-core instruction"""
    b = w.contiguous().view(torch.int32)
    return ((b + 0x0FFF + ((b >> 13) & 1)) & -0x2000).view(torch.float32)


def supported(x, H):
    return x.is_cuda and x.dim() == 3 and x.shape[0] <= 24 and H % 64 == 0 and x.shape[1] >= 2


def _ev_start():
    if TIMING is None: return None
    e = torch.cuda.Event(enable_timing=True); e.record(); return e


def _ev_end(kind, e0):
    if e0 is None: return
    e1 = torch.cuda.Event(enable_timing=True); e1.record(); TIMING.append((kind, e0, e1))


def report(tag=""):
    """print (and clear) the kernel / stack times collected since the last call: median over the calls, in ms"""
    if TIMING is None or not TIMING: return
    torch.cuda.synchronize(); import statistics as st
    d = {}
    for k, a, b in TIMING: d.setdefault(k, []).append(a.elapsed_time(b))
    TIMING.clear()
    print(f"IN-STEP TIMES {tag}: " + " | ".join(f"{k} {st.median(v):.1f} ms (n={len(v)})" for k, v in sorted(d.items())), flush=True)


def _mm32(a, b):
    """a @ b with fp16 inputs (fp32 accumulation) and an fp32 result"""
    try: return torch.mm(a, b, out_dtype=torch.float32)
    except TypeError: return (a.float() @ b.float())


class _GRUFast(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w_ih, w_hh, b_ih, b_hh):
        B, T, I = x.shape; H = w_hh.shape[1]; dev = x.device
        fwd, _, cu, _m = _load()
        out = torch.empty(B, T, H, device=dev, dtype=torch.float32); sav = torch.empty(B, T, 4 * H, device=dev, dtype=torch.float32)
        bhh = b_hh.detach().contiguous(); stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream); ctx.hfull = None
        if PERSIST and MODE == "fp16":
            pf, _x = _pers16("FULL"); bar = torch.zeros(64, device=dev, dtype=torch.int32)
            x16 = x.detach().half(); wih16 = w_ih.detach().half()
            gi = _mm32(x16.view(B * T, I), wih16.t()).view(B, T, 3 * H) + b_ih.detach()                       # (B, T, 3H): one big fp16 matmul
            hfull = torch.zeros(T + 1, B, H, device=dev, dtype=torch.float16)                                   # slot t+1 = h_t (fp16), slot 0 = 0
            w16 = w_hh.detach().half().contiguous(); ev = _ev_start()
            _One(cu, pf, H // 16, [w16, bhh, gi, out, sav, hfull, bar, B, T, H]).run(stream); _ev_end("fwd", ev)
            ctx.hfull = hfull; ctx.save_for_backward(x, w_ih, w_hh, out)
        else:
            with _tf32(): gi = torch.nn.functional.linear(x, w_ih, b_ih).contiguous()
            W = tf32_round(w_hh.detach())
            if PERSIST:
                pf, _x = _pers(); bar = torch.zeros(64, device=dev, dtype=torch.int32)
                _One(cu, pf, H // 16, [W, bhh, gi, out, sav, bar, B, T, H]).run(stream)
            else:
                t_c = ctypes.c_int(0); st = _Steps(cu, fwd, H // 16, [W, bhh, gi, out, sav, B, T, H, t_c], t_c, 128); st.run(range(T), stream)
            ctx.save_for_backward(x, w_ih, w_hh, out)
        ctx.sav = sav
        return out

    @staticmethod
    def backward(ctx, gout):
        x, w_ih, w_hh, out = ctx.saved_tensors; sav = ctx.sav; ctx.sav = None; B, T, I = x.shape; H = w_hh.shape[1]; dev = x.device
        _, bwd, cu, _m = _load()
        gout = gout.contiguous().float(); stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        if ctx.hfull is not None:
            hfull = ctx.hfull; ctx.hfull = None; bar = torch.zeros(64, device=dev, dtype=torch.int32)
            _x, pb = _pers16("FULL"); wt16 = w_hh.detach().t().contiguous().half()
            dgh16 = torch.empty(T, B, 3 * H, device=dev, dtype=torch.float16); dgi16 = torch.empty(T, B, 3 * H, device=dev, dtype=torch.float16)
            m = gout.abs().amax(); Sb = torch.exp2(torch.floor(torch.log2(512.0 / m.clamp_min(1e-30)))).clamp(max=2.0 ** 60).reshape(1).float()      # dgh * S stays far from the fp16 limit (65504)
            ev = _ev_start(); _One(cu, pb, H // 16, [wt16, sav, out, gout, dgh16, dgi16, dgh16, Sb, bar, B, T, H]).run(stream); _ev_end("bwd", ev)
            a16, g16 = dgh16.view(T * B, 3 * H), dgi16.view(T * B, 3 * H); iS = (1.0 / Sb).reshape(())
            d_whh = _mm32(a16.t(), hfull[:T].view(T * B, H)) * iS                                              # dgh^T . h_prev
            x_tb = x.detach().transpose(0, 1).contiguous().half().view(T * B, I)
            d_wih = _mm32(g16.t(), x_tb) * iS
            dx = (_mm32(g16, w_ih.detach().half()) * iS).view(T, B, I).transpose(0, 1).contiguous()
            d_bhh = a16.sum(0, dtype=torch.float32) * iS; d_bih = g16.sum(0, dtype=torch.float32) * iS
            return dx, d_wih, d_whh, d_bih, d_bhh
        dgh = torch.empty(B, T, 3 * H, device=dev, dtype=torch.float32); dgi = torch.empty_like(dgh)
        WT = tf32_round(w_hh.detach().t())
        if PERSIST and MODE in ("fp16", "mix"):
            bar = torch.zeros(64, device=dev, dtype=torch.int32)
            if MODE == "fp16":
                _x, pb = _pers16(); wt16 = w_hh.detach().t().contiguous().half(); gb = torch.empty(2, B, 3 * H, device=dev, dtype=torch.float16)
                m = gout.abs().amax(); Sb = torch.exp2(torch.floor(torch.log2(512.0 / m.clamp_min(1e-30)))).clamp(max=2.0 ** 60).reshape(1).float()
            else:
                _x, pb = _pers16("BWBF"); wt16 = w_hh.detach().t().contiguous().bfloat16(); gb = torch.empty(2, B, 3 * H, device=dev, dtype=torch.bfloat16); Sb = torch.ones(1, device=dev)
            _One(cu, pb, H // 16, [wt16, sav, out, gout, dgh, dgi, gb, Sb, bar, B, T, H]).run(stream)
        elif PERSIST:
            _, pb = _pers(); bar = torch.zeros(64, device=dev, dtype=torch.int32)
            _One(cu, pb, H // 16, [WT, sav, out, gout, dgh, dgi, bar, B, T, H]).run(stream)
        else:
            G = torch.empty(B, T, H, device=dev, dtype=torch.float32); t_c = ctypes.c_int(0)
            _Steps(cu, bwd, H // 16, [WT, sav, out, gout, G, dgh, dgi, B, T, H, t_c], t_c).run(range(T - 1, -1, -1), stream)
        hprev = torch.cat([torch.zeros(B, 1, H, device=dev, dtype=torch.float32), out[:, :-1]], 1)
        with _tf32():
            d_whh = dgh.view(-1, 3 * H).t() @ hprev.view(-1, H)
            d_wih = dgi.view(-1, 3 * H).t() @ x.reshape(-1, I); dx = (dgi.view(-1, 3 * H) @ w_ih).view(B, T, I)
        d_bhh = dgh.sum((0, 1)); d_bih = dgi.sum((0, 1))
        return dx, d_wih, d_whh, d_bih, d_bhh


def run(x, gru):
    """x (B, T, I) float32 -> (B, T, H); the parameters of the nn.GRU module `gru` (one layer, batch_first, unidirectional) receive their gradients"""
    return _GRUFast.apply(x.float().contiguous(), gru.weight_ih_l0, gru.weight_hh_l0, gru.bias_ih_l0, gru.bias_hh_l0)


# ------------------------------------------------------------------------------------------------ test + timing
def selftest(Hs=(256, 512, 1024), B=20, T=512, I=160, rounds=6, Tc=64, modes=("tf32", "fp16")):
    """python stream.py grufast [H ...] : the fast GRU (each recurrent-matmul precision) against cuDNN's (outputs, input and weight gradients; a float64 CPU run is the referee), then interleaved timing of forward+backward"""
    import torch.nn as nn, statistics as st
    global MODE
    dev = "cuda"; torch.manual_seed(0); old_mode = MODE
    print(f"device {torch.cuda.get_device_name(0)} | torch {torch.__version__}", flush=True)
    for H in Hs:
        gru = nn.GRU(I, H, batch_first=True).to(dev).train()
        x0 = torch.randn(B, Tc, I, device=dev) * 0.5; w = torch.randn(B, Tc, H, device=dev)                  # the correctness check runs on a shorter sequence (the float64 CPU referee is slow)
        def go(fast, dtype=None, device=dev):
            g = gru if dtype is None else nn.GRU(I, H, batch_first=True).to(device).to(dtype).train()
            if dtype is not None: g.load_state_dict({k: v.to(device).to(dtype) for k, v in gru.state_dict().items()})
            g.zero_grad(set_to_none=True); x = x0.to(device).to(dtype or torch.float32).clone().requires_grad_(True)
            o = run(x, g) if fast else g(x)[0]
            (o * w.to(device).to(dtype or torch.float32)).sum().backward()
            return o.detach().double().cpu(), x.grad.double().cpu(), [p.grad.double().cpu() for p in g.parameters()]
        try:
            torch.backends.cudnn.allow_tf32 = True
            ref = go(False, torch.float64, "cpu"); cud = go(False); torch.cuda.synchronize()
            def rel(a, b): return float((a - b).abs().max() / b.abs().max().clamp(min=1e-12))
            names = ["w_ih", "w_hh", "b_ih", "b_hh"]
            print(f"H={H}: vs float64 CPU | cuDNN     : out {rel(cud[0], ref[0]):.1e} dx {rel(cud[1], ref[1]):.1e} " + " ".join(f"d{n} {rel(a, b):.1e}" for n, a, b in zip(names, cud[2], ref[2])), flush=True)
            for mode in modes:
                MODE = mode; fst = go(True); torch.cuda.synchronize()
                print(f"H={H}: vs float64 CPU | fast {mode:5s}: out {rel(fst[0], ref[0]):.1e} dx {rel(fst[1], ref[1]):.1e} " + " ".join(f"d{n} {rel(a, b):.1e}" for n, a, b in zip(names, fst[2], ref[2])), flush=True)
        except Exception as e:
            print(f"H={H}: CHECK FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
            continue
        x1 = torch.randn(B, T, I, device=dev, requires_grad=True); w = torch.randn(B, T, H, device=dev); res = {"cuDNN": []}; res.update({"fast " + m: [] for m in modes})
        def step(mode):
            global MODE
            gru.zero_grad(set_to_none=True); x1.grad = None
            e0, e1, e2 = (torch.cuda.Event(enable_timing=True) for _ in range(3)); e0.record()
            if mode is None: o = gru(x1)[0]
            else: MODE = mode; o = run(x1, gru)
            e1.record(); (o * w).sum().backward(); e2.record(); torch.cuda.synchronize()
            return e0.elapsed_time(e1), e1.elapsed_time(e2)
        order = [None] + list(modes)
        for m in order: step(m)
        for r in range(rounds):
            for m in (order if r % 2 == 0 else order[::-1]): res["cuDNN" if m is None else "fast " + m].append(step(m))
        for k, v in res.items(): print(f"H={H} {k:10s}: forward med {st.median(a for a, _ in v):6.1f} ms | backward med {st.median(b for _, b in v):6.1f} ms | total med {st.median(a + b for a, b in v):6.1f} ms", flush=True)
        for m in modes: print(f"H={H}: fast {m} / cuDNN time (same rounds): {st.median([(f[0] + f[1]) / (c[0] + c[1]) for f, c in zip(res['fast ' + m], res['cuDNN'])]):.3f}", flush=True)
    MODE = old_mode
    print("GRUFAST DONE", flush=True)


def microbench(H=1024, B=20, steps=256, rounds=7):
    """python stream.py grumicro [H] : microseconds per time step of the forward and backward loops, variants interleaved (the clock of the card falls while it works).
    step = one launch per time step; tf32 / fp16 / mix = ONE persistent launch with a grid barrier between the steps (mix = fp16 forward, bf16 backward); PROF = with per-phase clock counters"""
    dev = "cuda"; T = steps; torch.manual_seed(0)
    variants = [("step", "step", ""), ("tf32", "tf32", ""), ("fp16", "fp16", ""), ("mix", "mix", "BWBF"), ("fp16 PROF", "fp16", "PROF"), ("tf32 PROF", "tf32", "PROF")]
    W = tf32_round(torch.randn(3 * H, H, device=dev) * (1.0 / H ** 0.5)); WT = tf32_round(W.t()).contiguous(); bhh = torch.randn(3 * H, device=dev) * 0.1
    gi = torch.randn(B, T, 3 * H, device=dev) * 0.5; sav = torch.rand(B, T, 4 * H, device=dev) * 0.8 + 0.1; dout = torch.randn(B, T, H, device=dev) * 0.01
    S0 = torch.exp2(torch.floor(torch.log2(512.0 / dout.abs().amax()))).reshape(1).float(); S1 = torch.ones(1, device=dev)
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    v = ctypes.c_int(0); fwd0, bwd0, cu, _m = _load(); cu.cuDeviceGetAttribute(ctypes.byref(v), 95, 0)
    print(f"device {torch.cuda.get_device_name(0)} | H={H} B={B} steps={steps} blocks={H // 16} | cooperative launch supported: {bool(v.value)} | scale S={float(S0):.0f}", flush=True)
    plans = {}; ref = {}
    for name, kind, defs in variants:
        try:
            out = torch.zeros(B, T, H, device=dev); sv = torch.zeros(B, T, 4 * H, device=dev); dgh = torch.zeros(B, T, 3 * H, device=dev); dgi = torch.zeros_like(dgh)
            bar = torch.zeros(64, device=dev, dtype=torch.int32); bar2 = torch.zeros(64, device=dev, dtype=torch.int32); nb = H // 16
            if kind == "step":
                tf = ctypes.c_int(0); tb = ctypes.c_int(0); G = torch.zeros(B, T, H, device=dev)
                sf = _Steps(cu, fwd0, nb, [W, bhh, gi, out, sv, B, T, H, tf], tf, 128); sb = _Steps(cu, bwd0, nb, [WT, sav, out, dout, G, dgh, dgi, B, T, H, tb], tb, 128)
                runf = lambda sf=sf: sf.run(range(T), stream); runb = lambda sb=sb: sb.run(range(T - 1, -1, -1), stream)
            elif kind == "tf32":
                fp, bp = _pers(defs)
                of = _One(cu, fp, nb, [W, bhh, gi, out, sv, bar, B, T, H]); ob = _One(cu, bp, nb, [WT, sav, out, dout, dgh, dgi, bar2, B, T, H])
            else:
                fp, bp = _pers16(defs); hb = torch.zeros(2, B, H, device=dev, dtype=torch.float16)
                if kind == "fp16": wt = WT.half().contiguous(); gb = torch.zeros(2, B, 3 * H, device=dev, dtype=torch.float16); Sx = S0
                else: wt = WT.bfloat16().contiguous(); gb = torch.zeros(2, B, 3 * H, device=dev, dtype=torch.bfloat16); Sx = S1
                of = _One(cu, fp, nb, [W.half().contiguous(), bhh, gi, out, sv, hb, bar, B, T, H]); ob = _One(cu, bp, nb, [wt, sav, out, dout, dgh, dgi, gb, Sx, bar2, B, T, H])
            if kind != "step":
                def runf(of=of, bar=bar): bar.zero_(); of.run(stream)
                def runb(ob=ob, bar2=bar2): bar2.zero_(); ob.run(stream)
            runf(); torch.cuda.synchronize(); runb(); torch.cuda.synchronize()
            if kind == "step": ref = dict(out=out.clone(), dgh=dgh.clone(), dgi=dgi.clone())
            else:
                rl = lambda a, b: float((a - b).abs().max() / b.abs().max())
                print(f"{name:10s}: vs step kernels (relative to the largest value): out {rl(out, ref['out']):.1e} dgh {rl(dgh, ref['dgh']):.1e} dgi {rl(dgi, ref['dgi']):.1e} | barrier flags fwd {int(bar[1])} bwd {int(bar2[1])} overflow {int(bar2[2])}", flush=True)
            plans[name] = (runf, runb, (bar, bar2))
        except Exception as e: print(f"{name}: FAILED {type(e).__name__} {str(e)[:300]}", flush=True)
    names = list(plans); res = {n: [] for n in names}
    def timed(fn):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True); e0.record(); fn(); e1.record(); torch.cuda.synchronize(); return e0.elapsed_time(e1) * 1000 / T
    for r in range(rounds + 1):
        order = names[r % len(names):] + names[:r % len(names)]
        for n in order:
            runf, runb, _x = plans[n]; a = timed(runf); b = timed(runb)
            if r > 0: res[n].append((a, b))
    import statistics as st
    for n in names:
        if "PROF" in n:
            for lab, b_ in (("fwd", plans[n][2][0]), ("bwd", plans[n][2][1])):
                c = b_.cpu()[8:18].numpy().view("int64").tolist(); tot = sum(c); us = st.median(a for a, _ in res[n]) if lab == "fwd" else st.median(b for _, b in res[n])
                print(f"{n:10s} {lab}: cycles/step prefetch {c[0] / T:.0f} | wait-barrier {c[1] / T:.0f} | matmul {c[2] / T:.0f} | epilogue {c[3] / T:.0f} | arrive {c[4] / T:.0f} | total {tot / T:.0f} = {us:.1f} us -> {tot / T / us / 1000:.2f} GHz", flush=True)
    for n in names: print(f"{n:10s}: forward {st.median(a for a, _ in res[n]):6.1f} us/step (best {min(a for a, _ in res[n]):6.1f}) | backward {st.median(b for _, b in res[n]):6.1f} us/step (best {min(b for _, b in res[n]):6.1f})", flush=True)
    print("GRUMICRO DONE", flush=True)
