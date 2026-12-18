"""compile kernels offline (no GPU needed) and show ptxas register / spill / smem usage:  python evalout/nvcc_check.py [module:SRCNAME ...]"""
import ctypes, sys, re
sys.path.insert(0, ".")
import ca_persistent as cap

def compile_v(src, arch="sm_89", extra=()):
    nv = ctypes.CDLL(cap._find_dll(["nvrtc64_*_0.dll", "nvrtc64_*.dll", "libnvrtc.so*"]))
    prog = ctypes.c_void_p(); r = nv.nvrtcCreateProgram(ctypes.byref(prog), src.encode(), b"k.cu", 0, None, None)
    opts = [f"--gpu-architecture={arch}".encode(), b"--std=c++14", b"-default-device", b"--ptxas-options=-v"] + [e.encode() for e in extra]
    arr = (ctypes.c_char_p * len(opts))(*opts); r = nv.nvrtcCompileProgram(prog, len(opts), arr)
    n = ctypes.c_size_t(); nv.nvrtcGetProgramLogSize(prog, ctypes.byref(n)); log = ctypes.create_string_buffer(n.value); nv.nvrtcGetProgramLog(prog, log)
    return r, log.value.decode(errors="replace")

if __name__ == "__main__":
    import pipes_fast as pf
    which = sys.argv[1] if len(sys.argv) > 1 else "CUDA_SRC2"
    src = getattr(pf, which).replace("__C__", "12").replace("__G__", "8")
    r, log = compile_v(src)
    print("rc", r)
    print(log[-3000:])
