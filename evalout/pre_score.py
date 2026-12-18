import sys, torch
sys.path.insert(0, "."); sys.path.insert(0, "evalout")
variant, state = sys.argv[2], sys.argv[3]; sys.argv = [sys.argv[0], sys.argv[1], variant, "0"]
import pre_train as P
torch.set_num_threads(4)
m = P.Speaker(True, 256, ptr=2 if variant == "ptr" else 0); m.load_state_dict(torch.load(state)); m.eval()
for name, items in P.tests.items():
    e, s, out = P.free(m, items)
    print(f"{variant} {name}: exact {e:.3f} letter match {s:.3f} (n={len(items)})  e.g. " + " | ".join(f"{a}->{b}" for a, b in out[:8]), flush=True)
