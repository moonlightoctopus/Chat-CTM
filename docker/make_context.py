"""Collects the code, small data files and queued jobs into docker/app for `docker build docker`.
The large .pt data and models are not copied: the container reads them from its /data mount (see docker/README.md).
python docker/make_context.py          (run from the ChatCTM folder; run again after changing data or code)"""
import glob, json, os, shutil, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); APP = os.path.join(HERE, "app")


def jobs():
    """after general practice, is a long plain round or more general practice better? From two seeds (nGa1, nGe1), one job each."""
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

    return {"z18a_plain_after_general": make("out/nGa1.pt", "out/nGp1.pt", False, "7"),
            "z18b_general_after_general": make("out/nGa1.pt", "out/nGq1.pt", True, "7"),
            "z19a_plain_after_general_s2": make("out/nGe1.pt", "out/nGr1.pt", False, "8"),
            "z19b_general_after_general_s2": make("out/nGe1.pt", "out/nGs1.pt", True, "8")}


def main():
    J = jobs()
    need = set()
    for j in J.values():
        a = j["args"]
        for k in ("--data", "--data2", "--test_data", "--recall", "--recall_test", "--math_test", "--cot", "--ops_map", "--recipe"):
            if k in a: need.update(a[a.index(k) + 1].split(","))
    missing = []
    shutil.rmtree(APP, ignore_errors=True)
    for d in ("run/evalout", "queue"): os.makedirs(os.path.join(APP, d))
    for f in glob.glob(os.path.join(ROOT, "*.py")) + glob.glob(os.path.join(ROOT, "*.json")) + glob.glob(os.path.join(ROOT, "evalout", "*.py")) + glob.glob(os.path.join(ROOT, "evalout", "*.json")):
        shutil.copy(f, os.path.join(APP, "run", os.path.relpath(f, ROOT)))
    for n in sorted(n for n in need if not n.endswith(".pt")) + ["data_dict_en.txt"]:
        src = next((p for p in (os.path.join(ROOT, n), os.path.join(ROOT, "evalout", n)) if os.path.isfile(p)), None)
        if src is None: missing.append(n); continue
        shutil.copy(src, os.path.join(APP, "run", os.path.basename(n)))
    for name, j in J.items():
        json.dump(j, open(os.path.join(APP, "queue", name + ".json"), "w"))
    size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(APP) for f in fs)
    print(f"docker/app: {size / 1e6:.0f} MB | jobs: {', '.join(J)}")
    if missing: sys.exit("MISSING: " + " ".join(missing))


if __name__ == "__main__":
    main()
