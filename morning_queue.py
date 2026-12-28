"""Build the 05:00 Spark jobs (run AFTER the patch is pushed and the container restarted).  python morning_queue.py [outdir]  (default: the Spark queue).  Names sort ahead of z45b..."""
import json, os, sys
R = "Z:/llm-training-grounds/output/2026-12-20-103932/"; Q = sys.argv[1] if len(sys.argv) > 1 else R + "queue/"
def mk(name, src, out, seed, extra=(), init=None, steps=None):
    b = json.load(open(R + src)); x = b["args"]
    x[x.index("--out") + 1] = f"out/{out}.pt"; x[x.index("--seed") + 1] = str(seed)
    if init: x[x.index("--init") + 1] = init
    if steps: x[x.index("--max_steps") + 1] = str(steps)
    x += list(extra)
    json.dump(b, open(Q + name + ".tmp", "w")); os.replace(Q + name + ".tmp", Q + name + ".json")
A, B = "done/z37a_which2_equal_s16.json", "done/z37b_which2_equal_s17.json"
def small(x):                                   # hardware-sized model: speech GRU 1024 -> 256, hearing area 384 -> 128, six-neighbour core
    x[x.index("--motor") + 1] = "256"
mk("z45aa_ft_noise_s16", A, "nIv1", 31, ["--pipe_noise", "0.05,0.005,0.03"], "out/nIm1.pt", 4000)      # noise-aware fine-tune of the trained both-recipe model
mk("z45ab_ft_ctrl_s16", A, "nIv2", 31, [], "out/nIm1.pt", 4000)                                         # same fine-tune WITHOUT noise (control)
mk("z45ac_small_s16", A, "nIv8", 16, ["--axis_only", "--area_h", "128"])                                # SMALL model from the nUc3 core (new small GRU/hearing area), same recipe as nIm1
json_fix = os.path.join(Q, "z45ac_small_s16.json"); b = json.load(open(json_fix)); small(b["args"]); json.dump(b, open(json_fix + ".tmp", "w")); os.replace(json_fix + ".tmp", json_fix)
mk("z45ad_ft_prune50_s16", A, "nIv6", 31, ["--prune", "50"], "out/nIm1.pt", 4000)                        # one-shot 50% magnitude prune of nIm1, then 4000 steps with the zeros held
mk("z45ae_axis_s16", A, "nIv3", 16, ["--axis_only"])                                                       # 6-neighbour core only, same recipe/seed as nIm1
mk("z45af_ft_noise2_s16", A, "nIv5", 31, ["--pipe_noise", "0.1,0.01,0.05"], "out/nIm1.pt", 4000)        # stronger noise
mk("z45ag_ft_prune75_s16", A, "nIv7", 31, ["--prune", "75"], "out/nIm1.pt", 4000)
mk("z45ah_axis_s17", B, "nIv4", 17, ["--axis_only"])
print(sorted(os.listdir(Q)))
