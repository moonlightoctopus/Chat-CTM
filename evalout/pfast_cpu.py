import sys; sys.path.insert(0, '.')
import torch, pipes_fast, stream
torch.set_num_threads(4)
pipes_fast.selftest(sys.argv[1] if len(sys.argv) > 1 else None, device="cpu")
