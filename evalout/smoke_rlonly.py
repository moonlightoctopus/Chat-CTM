"""CPU smoke test of --rl_only: a short real stream.py run from nUp1 (tiny batch), then reload; checks what changed and what stayed."""
import json, os, subprocess, sys, tempfile
sys.path.insert(0, ".")
a = json.load(open("evalout/rl_base_args.json"))["args"]
def drop(k, n=1):
    if k in a: i = a.index(k); del a[i:i + 1 + n]
def setv(k, v): a[a.index(k) + 1] = v
for k in ("--fast_loss", "--fast_gru", "--amp"): drop(k, 0)
for k in ("--fast_impl", "--pmath", "--data2", "--data2_tags", "--math_test", "--recall_test"): drop(k)
out = os.path.join(tempfile.gettempdir(), "nSmokeRL.pt")
setv("--init", "pilot/nUp1.pt"); setv("--data", "data_und.pt"); setv("--voice", "v0"); setv("--test_data", "data_recall_test.pt"); setv("--out", out); setv("--final_eval", "0"); setv("--minutes", "4"); setv("--bs", "2")
if "evalout" not in a[a.index("--recipe") + 1] and not os.path.exists(a[a.index("--recipe") + 1]): setv("--recipe", "evalout/rq_ctc_lr2.py")
mode = sys.argv[1] if len(sys.argv) > 1 else "good_no"
a += sys.argv[2:]
a += ["--rl_only", "--rl_memory", "--rl_tries", "2", "--rl_bs", "4", "--rl_temp", "1.6", "--rl_reward", mode, "--rl_lr_mult", "0.25", "--rl_w", "1.0"]
r = subprocess.run([sys.executable, "stream.py"] + a, capture_output=True, text=True, timeout=560, env=dict(os.environ, OMP_NUM_THREADS="6"))
lines = (r.stdout + r.stderr).split("\n")
print("exit", r.returncode); print("\n".join(l[:200] for l in lines if l.startswith(("REWARD", "RL update", "LEARNED", "MEMORY", "done")) or "Traceback" in l))
if r.returncode: print("\n".join(lines[-25:])); sys.exit(1)
import torch
a0 = torch.load("pilot/nUp1.pt", map_location="cpu")["model"]; a1 = torch.load(out, map_location="cpu")["model"]
def moved(pref): 
    d = [float((a0[k].float() - a1[k].float()).abs().max() / (a0[k].float().abs().max() + 1e-12)) for k in a0 if k in a1 and a0[k].shape == a1[k].shape and a0[k].is_floating_point() and k.startswith(pref)]
    return max(d) if d else 0.0
print("largest relative change - hearing/core (should be ~0):", f"{max(moved(x) for x in ('ear', 'layers', 'hear_area', 'hear_head', 'emb')):.1e}", "| speech area / mouth / memory look:", f"{max(moved(x) for x in ('motor', 'mouth', 'listen')):.1e}")
