"""python stream.py fmamicro : how fast does one SM execute FFMA when the weight operand comes from (a) the constant bank (kernel parameter, as in pipes_fast4 v5), (b) registers, (c) shared memory broadcast (LDS.128)?
512 threads per block, 1 block per SM, 324 FFMA per thread per iteration (the 27-tap x 12-channel stencil shape).  Prints FFMA per clock per SM (peak of an Ada SM = 128)."""
import ctypes, os, time, numpy as np, torch
import ca_persistent as cap

SRC = r'''
#define C 12
struct Wp { float dw[27 * C]; float bd[C]; float P[2 * C * C]; float bp[2 * C]; };
#define UNR(BODY) _Pragma("unroll") for (int tap = 0; tap < 27; tap++) { _Pragma("unroll") for (int c = 0; c < C; c++) { BODY } }

extern "C" __global__ void __launch_bounds__(512, 1)
fma_const(float* __restrict__ out, long long* __restrict__ cyc, const Wp w, int iters)
{
    float acc[C], x[C];
    #pragma unroll
    for (int c = 0; c < C; c++) { acc[c] = 0.f; x[c] = 0.001f * (threadIdx.x + c); }
    __syncthreads(); const long long t0 = clock64();
    for (int it = 0; it < iters; it++) {
        UNR(acc[c] = fmaf(x[c], w.dw[tap * C + c], acc[c]);)
        #pragma unroll
        for (int c = 0; c < C; c++) x[c] = fmaf(acc[c], 1e-9f, x[c]);
    }
    const long long t1 = clock64();
    float s = 0.f;
    #pragma unroll
    for (int c = 0; c < C; c++) s += acc[c];
    out[blockIdx.x * 512 + threadIdx.x] = s; if (threadIdx.x == 0) cyc[blockIdx.x] = t1 - t0;
}

extern "C" __global__ void __launch_bounds__(512, 1)
fma_reg(float* __restrict__ out, long long* __restrict__ cyc, const float* __restrict__ wsrc, int iters)
{
    float acc[C], x[C], wr[C];
    #pragma unroll
    for (int c = 0; c < C; c++) { acc[c] = 0.f; x[c] = 0.001f * (threadIdx.x + c); wr[c] = wsrc[c] * (1.f + 0.001f * threadIdx.x); }   // per-thread values: the compiler cannot make them constants
    __syncthreads(); const long long t0 = clock64();
    for (int it = 0; it < iters; it++) {
        UNR(acc[c] = fmaf(x[c], wr[(tap + c) % C], acc[c]);)
        #pragma unroll
        for (int c = 0; c < C; c++) x[c] = fmaf(acc[c], 1e-9f, x[c]);
    }
    const long long t1 = clock64();
    float s = 0.f;
    #pragma unroll
    for (int c = 0; c < C; c++) s += acc[c];
    out[blockIdx.x * 512 + threadIdx.x] = s; if (threadIdx.x == 0) cyc[blockIdx.x] = t1 - t0;
}

extern "C" __global__ void __launch_bounds__(512, 1)
fma_lds(float* __restrict__ out, long long* __restrict__ cyc, const float* __restrict__ wsrc, int iters)
{
    extern __shared__ float4 sw[];                                  // 81 float4 = the 324 weights of the stencil
    if (threadIdx.x < 81) sw[threadIdx.x] = make_float4(wsrc[4 * threadIdx.x], wsrc[4 * threadIdx.x + 1], wsrc[4 * threadIdx.x + 2], wsrc[4 * threadIdx.x + 3]);
    float acc[C], x[C];
    #pragma unroll
    for (int c = 0; c < C; c++) { acc[c] = 0.f; x[c] = 0.001f * (threadIdx.x + c); }
    __syncthreads(); const long long t0 = clock64();
    for (int it = 0; it < iters; it++) {
        #pragma unroll
        for (int tap = 0; tap < 27; tap++) {
            #pragma unroll
            for (int q = 0; q < 3; q++) { const float4 wq = sw[tap * 3 + q];
                acc[4 * q] = fmaf(x[4 * q], wq.x, acc[4 * q]); acc[4 * q + 1] = fmaf(x[4 * q + 1], wq.y, acc[4 * q + 1]);
                acc[4 * q + 2] = fmaf(x[4 * q + 2], wq.z, acc[4 * q + 2]); acc[4 * q + 3] = fmaf(x[4 * q + 3], wq.w, acc[4 * q + 3]); }
        }
        #pragma unroll
        for (int c = 0; c < C; c++) x[c] = fmaf(acc[c], 1e-9f, x[c]);
    }
    const long long t1 = clock64();
    float s = 0.f;
    #pragma unroll
    for (int c = 0; c < C; c++) s += acc[c];
    out[blockIdx.x * 512 + threadIdx.x] = s; if (threadIdx.x == 0) cyc[blockIdx.x] = t1 - t0;
}
'''


def run(iters=200, blocks=20, reps=3):
    torch.cuda.init(); torch.zeros(1, device="cuda"); maj, mnr = torch.cuda.get_device_capability()
    cub, log = cap.compile_cubin(f"sm_{maj}{mnr}", SRC)
    cu = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")
    mod = ctypes.c_void_p(); r = cu.cuModuleLoadData(ctypes.byref(mod), cub)
    if r: raise RuntimeError(f"cuModuleLoadData {r}")
    def fn(name):
        f = ctypes.c_void_p(); r = cu.cuModuleGetFunction(ctypes.byref(f), mod, name.encode())
        if r: raise RuntimeError(f"{name}: {r}")
        return f
    out = torch.zeros(blocks * 512, device="cuda"); cyc = torch.zeros(blocks, dtype=torch.int64, device="cuda")
    wh = np.random.RandomState(0).randn(648).astype(np.float32) * 0.1; wstruct = (ctypes.c_float * 648).from_buffer_copy(wh.tobytes()); wdev = torch.tensor(wh, device="cuda")
    print(f"device {torch.cuda.get_device_name(0)} | {blocks} blocks x 512 threads | {iters} iterations x 324 FFMA", flush=True)
    for name, shared, arg in (("fma_const", 0, wstruct), ("fma_reg", 0, wdev), ("fma_lds", 81 * 16, wdev)):
        f = fn(name)
        if shared: cu.cuFuncSetAttribute(f, 8, ctypes.c_int(shared))
        po, pc = ctypes.c_void_p(out.data_ptr()), ctypes.c_void_p(cyc.data_ptr()); pa = ctypes.c_void_p(arg.data_ptr()) if torch.is_tensor(arg) else arg; it = ctypes.c_int(iters)
        holds = [po, pc, pa, it]; ptrs = (ctypes.c_void_p * 4)(*[ctypes.cast(ctypes.byref(h), ctypes.c_void_p) for h in holds]); stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        for rep in range(reps + 1):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True); e0.record()
            rr = cu.cuLaunchKernel(f, blocks, 1, 1, 512, 1, 1, shared, stream, ptrs, None)
            if rr: raise RuntimeError(f"launch {name}: {rr}")
            e1.record(); torch.cuda.synchronize()
        cy = cyc.cpu().numpy(); cpi = float(np.median(cy)) / iters; ffma = 512 * 324 / cpi
        print(f"{name:10s}: {cpi:8.0f} cycles per iteration (median block) -> {ffma:6.1f} FFMA per clock per SM (peak 128) | wall {e0.elapsed_time(e1):.2f} ms | out checksum {float(out.sum()):.3e}", flush=True)
    print("FMAMICRO DONE", flush=True)


if __name__ == "__main__": run()
