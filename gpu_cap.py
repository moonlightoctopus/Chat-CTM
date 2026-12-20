"""Optional per-process GPU memory cap, set by the CTM_GPU_FRACTION environment variable (docker-compose.yaml sets it on dgx-spark).

Unset or empty: no cap, so laptop and Windows runs are unchanged.  Otherwise a number in (0, 1]: the share of the GPU's memory this
process may allocate.  Call apply_gpu_fraction() once, before the first CUDA allocation."""

import math
import os

import torch


def apply_gpu_fraction():
    """Apply CTM_GPU_FRACTION; return the fraction set, or None when no cap was set.  A bad value stops the run with a clear message."""
    raw = os.environ.get("CTM_GPU_FRACTION", "").strip()
    if not raw:
        return None
    try:
        fraction = float(raw)
    except ValueError:
        fraction = math.nan
    if not (math.isfinite(fraction) and 0 < fraction <= 1):
        raise SystemExit(f"CTM_GPU_FRACTION={raw!r} is not a number in (0, 1]")
    if not torch.cuda.is_available():
        return None
    torch.cuda.set_per_process_memory_fraction(fraction)
    print(f"GPU memory cap: {fraction:.2f} of the device", flush=True)
    return fraction
