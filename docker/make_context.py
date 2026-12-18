"""Collects everything the GPU laptop needed into docker/app (code, practice and test data, models, queued jobs), so `docker build docker` is self-contained.
python docker/make_context.py          (run from the ChatCTM folder; run again after changing data or code)"""
import glob, json, os, shutil, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); APP = os.path.join(HERE, "app")
MODELS = "nUm1 nUn1 nUs1 nUv1 nUc3 nUd3".split()          # the current line: chat model nUc3, general-training start nUv1, controls


def jobs():
    """the three rounds that were queued on the laptop (z13a general, z13b its control, z13c second general round), rebuilt from the saved job settings"""
    base = json.load(open(os.path.join(ROOT, "evalout", "rl_base_args.json")))["args"]

    def make(init, out, gen, seed):
        a = list(base)
        def setv(k, v):
            if k in a: a[a.index(k) + 1] = v
            else: a.extend([k, v])
        def get(k): return a[a.index(k) + 1]
        setv("--init", init); setv("--out", out); setv("--seed", seed)
        setv("--recall_p", "0.30"); setv("--recall_multi", "0.8"); setv("--recall_first", "0.6")
        if gen: setv("--data2", get("--data2") + ",data_und_gen.pt,data_und_gen.pt"); setv("--recall", "data_recall_gen.pt")
        return dict(action="stream", args=a)

    return {"z13a_general": make("out/nUv1.pt", "out/nGa1.pt", True, "5"),
            "z13b_general_ctl": make("out/nUv1.pt", "out/nGc1.pt", False, "5"),
            "z13c_general2": make("out/nGa1.pt", "out/nGa2.pt", True, "6")}


def main():
    J = jobs()
    need = set()
    for j in J.values():
        a = j["args"]
        for k in ("--data", "--data2", "--test_data", "--recall", "--recall_test", "--math_test", "--cot", "--ops_map", "--recipe"):
            if k in a: need.update(a[a.index(k) + 1].split(","))
    missing = []
    shutil.rmtree(APP, ignore_errors=True)
    for d in ("run/out", "run/evalout", "queue"): os.makedirs(os.path.join(APP, d))
    for f in glob.glob(os.path.join(ROOT, "*.py")) + glob.glob(os.path.join(ROOT, "*.json")) + glob.glob(os.path.join(ROOT, "evalout", "*.py")) + glob.glob(os.path.join(ROOT, "evalout", "*.json")):
        shutil.copy(f, os.path.join(APP, "run", os.path.relpath(f, ROOT)))
    for n in sorted(need) + ["data_p16uc.pt", "data_p16v.pt", "data_recall_testbig.pt", "data_dict_en.txt"]:
        src = next((p for p in (os.path.join(ROOT, n), os.path.join(ROOT, "evalout", n)) if os.path.isfile(p)), None)
        if src is None: missing.append(n); continue
        shutil.copy(src, os.path.join(APP, "run", os.path.basename(n)))
    for m in MODELS:
        src = os.path.join(ROOT, "pilot", m + ".pt")
        if os.path.isfile(src): shutil.copy(src, os.path.join(APP, "run", "out", m + ".pt"))
        else: missing.append("pilot/" + m + ".pt")
    for name, j in J.items():
        json.dump(j, open(os.path.join(APP, "queue", name + ".json"), "w"))
    size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(APP) for f in fs)
    print(f"docker/app: {size / 1e9:.2f} GB | jobs: {', '.join(J)}")
    if missing: sys.exit("MISSING: " + " ".join(missing))


if __name__ == "__main__":
    main()
