"""offline (no GPU) compile of the persistent pipes kernels with NVRTC:  python evalout/nvcc_check4.py
prints, per kernel of v2 (pipes_fast.py) and v4 / v5 (pipes_fast4.py, with its math options): registers, spills, static smem"""
import re, sys
sys.path.insert(0, ".")
from evalout.nvcc_check import compile_v
import pipes_fast as pf, pipes_fast4 as p4


def report(name, src, arch="sm_89"):
    r, log = compile_v(src, arch)
    if r != 0:
        print(f"{name}: COMPILE FAILED rc={r}\n{log[-2500:]}"); return None
    out = {}
    # ptxas prints, per function:  'Compiling entry function 'X' ... ' then 'N bytes stack frame, S bytes spill stores, L bytes spill loads' and 'Used R registers, ...'
    for m in re.finditer(r"Compiling entry function '(\w+)'.*?(?=Compiling entry function|\Z)", log, re.S):
        body = m.group(0); fn = m.group(1)
        regs = re.search(r"Used (\d+) registers", body); sp = re.search(r"(\d+) bytes spill stores, (\d+) bytes spill loads", body); sm = re.search(r"(\d+) bytes smem", body)
        out[fn] = (int(regs.group(1)) if regs else -1, int(sp.group(1)) if sp else -1, int(sp.group(2)) if sp else -1, int(sm.group(1)) if sm else -1)
    print(f"{name:26s} " + " | ".join(f"{fn}: {v[0]} regs, spill st {v[1]} B / ld {v[2]} B, smem {v[3]}" for fn, v in out.items()))
    return out


def sub(src, flags=""):
    return "".join(f"#define {f} 1\n" for f in flags.split()) + src.replace("__C__", "12").replace("__G__", "8")


if __name__ == "__main__":
    report("v2 production", sub(pf.CUDA_SRC2))
    report("v4", sub(p4.CUDA_SRC4))
    for fl in ("", "FASTSIG", "FASTMATH", "FASTMATH FASTTANH"):
        report("v5 " + (fl or "accurate"), sub(p4.CUDA_SRC5, fl))
    # the profiling builds must also compile
    report("v2 PROF", sub(pf.CUDA_SRC2, "PROF"))
    report("v5 PROF", sub(p4.CUDA_SRC5, "PROF"))
