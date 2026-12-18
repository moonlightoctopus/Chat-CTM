"""python evalout/ablate_mem.py ckpt.pt : does the model USE its listening memory?  Score with it, with it switched off, and with the old speech output switched off."""
import runpy, sys, torch
ck = torch.load(sys.argv[1], map_location="cpu")
for tag, keys in (("memory OFF", ("listen.out.weight", "listen.out.bias")), ("old speech-area output OFF", ("motor_out.weight", "motor_out.bias"))):
    c = dict(ck, model=dict(ck["model"]))
    for k in keys: c["model"][k] = torch.zeros_like(c["model"][k])
    p = f"evalout/_ablate.pt"; torch.save(c, p)
    print(f"==== {tag} ====", flush=True); sys.argv = ["score_echo", p]; runpy.run_path("evalout/score_echo.py", run_name="__main__")
