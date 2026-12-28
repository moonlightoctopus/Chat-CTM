"""MAC per frame of a checkpoint (forward): every 2-D weight (Linear/GRU, used once per frame) + the pipe core (shared kernels x cells).  python mac_count.py ckpt.pt ..."""
import sys, torch
for path in sys.argv[1:]:
    ck = torch.load(path, map_location="cpu"); sd = ck["model"]; cfg = ck["cfg"]; G = cfg.get("ca_g", 8)
    dense = sum(v.numel() for k, v in sd.items() if v.dim() == 2 and not k.startswith("emb") and ".cell" not in k)
    core = 0
    for k, v in sd.items():
        if k.startswith("layers.") and k.endswith("pipes.0.weight"): core += int((v != 0).sum()) * G ** 3          # depthwise taps (zeros are skipped multiplies)
        if k.startswith("layers.") and k.endswith("pipes.1.weight"): core += v.numel() * G ** 3                     # 1x1 channel mix per cell
    print(f"{path}: dense {dense/1e6:.2f}M + core {core/1e6:.2f}M = {(dense+core)/1e6:.2f}M MAC/frame (forward); params {sum(v.numel() for v in sd.values())/1e6:.2f}M")
