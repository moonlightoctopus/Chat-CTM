"""Genetic algorithm over TRAINING RECIPES - runs on the GPU laptop (no waiting on file transfers).   python stream.py evolve --gens 4 --minutes 22 --init out/lap_replyquiet.pt

A recipe is a small python file (see stream.load_recipe): PARAMS = {...} plus optional hooks  lr_mult(frac) / token_weights(TG, wins, S, LATENCY, QUIET) / augment(M, FB, TG, wins).
Each generation trains K recipes for a few minutes from the SAME checkpoint (the parent is re-run as a control: scores are noisy), judges each on all unseen phrasings with
seeded free-running answers (FITNESS = exact + 0.25 * letter-match), keeps the best, and mutates it.
Mutants come from  (1) <relay>/data/evolve_pool/*.py  - written continuously by a local LLM on the PC (evolve_llm.py) and validated there,
                   (2) this file's own random mutations (numeric settings, hand-written hooks) when no LLM mutant is ready.
Everything is logged under <relay>/results/evolve/ (state.json, log.jsonl, best_recipe.py, every recipe tried)."""
import json, math, os, random, re, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
_JOB = [None]


def _kill_with_me(proc):
    """Windows: put the child in a job object that is killed when THIS process dies (the laptop agent stops a job by killing only its main process; without this the training subprocess would keep the GPU busy)"""
    if os.name != "nt": return
    try:
        import ctypes
        from ctypes import wintypes
        k = ctypes.WinDLL("kernel32", use_last_error=True)
        if _JOB[0] is None:
            h = k.CreateJobObjectW(None, None)
            class _BASIC(ctypes.Structure): _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64), ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t), ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD), ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD)]
            class _IO(ctypes.Structure): _fields_ = [(n, ctypes.c_uint64) for n in ("a", "b", "c", "d", "e", "f")]
            class _EXT(ctypes.Structure): _fields_ = [("Basic", _BASIC), ("Io", _IO), ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]
            info = _EXT(); info.Basic.LimitFlags = 0x2000                                  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            k.SetInformationJobObject(h, 9, ctypes.byref(info), ctypes.sizeof(info)); _JOB[0] = h
        k.AssignProcessToJobObject(_JOB[0], wintypes.HANDLE(int(proc._handle)))
    except Exception as ex_: print("evolve: job object failed:", ex_, flush=True)


def find_relay():
    for c in (os.environ.get("CTM_RELAY"), os.path.join(os.path.expanduser("~"), "OneDrive", "ChatCTM_relay"), os.path.join(os.path.expanduser("~"), "OneDrive - Personal", "ChatCTM_relay")):
        if c and os.path.isfile(os.path.join(c, "agent", "gpu_agent.py")): return c
    return None


SEED = '''# training recipe: the current best (lap_replyquiet): classifiers through the whole reply, quiet moments inside a reply weighted like letters
PARAMS = dict(first_w=3.0, reply_quiet=5.0, aux_w=0.5, kind_w=0.5, ctc_w=0.5, surprise_w=0.5, fb_noise=0.05, spont=0.03, lr=1e-3, quiet_w=0.2, ema=0.998, aux_span="full", splice_p=0.0)
'''

HOOKS = {   # hand-written building blocks the random mutator can add (so the algorithm works with no LLM at all)
    "tw_ends": '''
def token_weights(TG, wins, S, LATENCY, QUIET):
    w = torch.ones(TG.shape)
    for b, ws in enumerate(wins):
        for (p0, pend, rend, reply, say) in ws:
            s0 = pend + LATENCY; e0 = min(s0 + len(reply) * S, TG.shape[1])
            w[b, s0:min(s0 + 2 * S, TG.shape[1])] *= %(a).2f
            w[b, max(e0 - 2 * S, 0):min(e0 + 4, TG.shape[1])] *= %(b).2f
    return w
''',
    "tw_long": '''
def token_weights(TG, wins, S, LATENCY, QUIET):
    w = torch.ones(TG.shape)
    for b, ws in enumerate(wins):
        for (p0, pend, rend, reply, say) in ws:
            s0 = pend + LATENCY; e0 = min(s0 + len(reply) * S + 6, TG.shape[1])
            w[b, s0:e0] *= 1.0 + len(reply) / %(a).1f
    return w
''',
    "aug_gain": '''
def augment(M, FB, TG, wins):
    g = 1.0 + %(a).3f * (torch.rand(M.shape[0], 1, 1) * 2 - 1)
    return M * g + %(b).3f * torch.randn(M.shape), FB
''',
    "aug_frames": '''
def augment(M, FB, TG, wins):
    keep = (torch.rand(M.shape[0], M.shape[1], 1) > %(a).3f).float()
    return M * keep, FB
''',
    "lr_cos": '''
def lr_mult(frac):
    return %(b).2f + (1.0 - %(b).2f) * 0.5 * (1 + math.cos(math.pi * frac))
''',
    "lr_warm": '''
def lr_mult(frac):
    return min(1.0, frac / %(a).2f + 0.2) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
''',
}
HOOK_KIND = {"tw_ends": "token_weights", "tw_long": "token_weights", "aug_gain": "augment", "aug_frames": "augment", "lr_cos": "lr_mult", "lr_warm": "lr_mult"}


def parse_params(src):
    m = re.search(r"^PARAMS\s*=\s*dict\((.*?)\)\s*$", src, re.S | re.M)
    return eval("dict(" + m.group(1) + ")", {"__builtins__": {"dict": dict}}, {}) if m else {}


def write_params(src, params):
    body = ", ".join(f"{k}={v!r}" for k, v in params.items()); new = f"PARAMS = dict({body})"
    return re.sub(r"^PARAMS\s*=\s*dict\(.*?\)\s*$", new, src, count=1, flags=re.S | re.M) if re.search(r"^PARAMS\s*=", src, re.M) else new + "\n" + src


def strip_hook(src, name):
    return re.sub(r"\ndef %s\(.*?(?=\ndef |\Z)" % name, "\n", src, flags=re.S)


def random_mutation(src, rng):
    """numeric settings jittered in log space; sometimes a hand-written hook is added / replaced; returns (new source, description)"""
    p = parse_params(src); desc = []
    keys = [k for k in p if isinstance(p[k], (int, float))]
    for k in rng.sample(keys, k=min(len(keys), rng.randint(1, 3))):
        old = p[k]; lim = {"fb_noise": (0.0, 0.3), "spont": (0.0, 0.2), "ema": (0.99, 0.9995), "splice_p": (0.0, 0.6), "quiet_w": (0.05, 0.6), "lr": (3e-4, 3e-3)}.get(k, (0.0, 20.0))
        new = old * math.exp(rng.gauss(0, 0.5)) if old > 0 else rng.uniform(0, 0.1)
        if k == "splice_p": new = rng.choice([0.0, 0.15, 0.3, 0.45])
        p[k] = round(min(lim[1], max(lim[0], new)), 5); desc.append(f"{k} {old}->{p[k]}")
    if rng.random() < 0.3: p["rl_w"] = rng.choice([0.3, 0.6, 1.0]); desc.append(f"rl_w {p['rl_w']}")
    if rng.random() < 0.35: p["aux_span"] = rng.choice(["pre", "full"]); desc.append(f"aux_span {p['aux_span']}")
    out = write_params(src, p)
    if rng.random() < 0.6:
        h = rng.choice(list(HOOKS)); out = strip_hook(out, HOOK_KIND[h]).rstrip() + "\n" + HOOKS[h] % dict(a=rng.choice([0.05, 0.1, 0.2, 2.0, 3.0, 5.0, 10.0]) if h not in ("tw_ends",) else rng.choice([1.5, 2.0, 3.0]),
                                                                  b=rng.choice([0.02, 0.1, 0.3]) if h != "tw_ends" else rng.choice([1.5, 2.0, 3.0])); desc.append("hook " + h)
    return out, "; ".join(desc) or "no change"


def check_recipe(path):
    """validate in a subprocess (timeout) with dummy tensors: loads, hooks return the right shapes with finite values"""
    code = ("import sys, torch; sys.path.insert(0, %r); import stream; R = stream.load_recipe(%r); S, L, Q = 2, 12, 256\n"
            "TG = torch.full((2, 120), Q); TG[:, 40:50] = 100; wins = [[(5, 30, 70, 'five', 'five')], [(5, 30, 70, 'ten', 'ten')]]\n"
            "M = torch.randn(2, 120, 40); FB = torch.full((2, 120), 257)\n"
            "if 'token_weights' in R:\n    w = R['token_weights'](TG, wins, S, L, Q); assert w.shape == TG.shape and torch.isfinite(w).all()\n"
            "if 'augment' in R:\n    M2, F2 = R['augment'](M, FB, TG, wins); assert M2.shape == M.shape and F2.shape == FB.shape and torch.isfinite(M2).all()\n"
            "if 'lr_mult' in R:\n    assert all(0 <= float(R['lr_mult'](f / 10)) <= 3 for f in range(11))\n"
            "print('OK')\n") % (HERE, path)
    try:
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=90)
        return r.stdout.strip().endswith("OK"), (r.stderr or r.stdout)[-300:]
    except Exception as e:
        return False, str(e)


def run_variant(name, recipe_path, base_args, init, minutes, outdir, final_reps, log_path, rates="1,1,2,2,4,4"):
    args = list(base_args)
    def setv(flag, val):
        if flag in args: args[args.index(flag) + 1] = val
        else: args.extend([flag, val])
    setv("--init", init); setv("--minutes", str(minutes)); setv("--out", f"out/{name}.pt"); setv("--eval_every", "100000"); setv("--probe_every", "0")
    if rates and rates != "none": setv("--pipe_rates", rates)                                                     # slow top layers: 1.5x more training steps per minute at the same quality
    args += ["--recipe", recipe_path, "--final_eval", str(final_reps)]
    t0 = time.time()
    with open(log_path, "w", encoding="utf8") as log:
        r = subprocess.Popen([sys.executable, "-u", os.path.join(HERE, "stream.py"), "train"] + args, cwd=os.getcwd(), stdout=log, stderr=subprocess.STDOUT)
        _kill_with_me(r)
        try: r.wait(timeout=int(minutes * 60 * 2.2 + 900))
        except subprocess.TimeoutExpired: r.kill()
    txt = open(log_path, encoding="utf8", errors="ignore").read()
    m = re.search(r"FITNESS exact ([0-9.]+) match ([0-9.]+) fit ([0-9.]+)", txt)
    res = dict(name=name, exact=float(m.group(1)), match=float(m.group(2)), fit=float(m.group(3)), rc=r.returncode, minutes=round((time.time() - t0) / 60, 1)) if m else dict(name=name, exact=0.0, match=0.0, fit=0.0, rc=r.returncode, minutes=round((time.time() - t0) / 60, 1), error=txt[-400:])
    return res


def main(argv):
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--gens", type=int, default=4); ap.add_argument("--k", type=int, default=5); ap.add_argument("--minutes", type=float, default=16); ap.add_argument("--rates", default="1,1,2,2,4,4")
    ap.add_argument("--init", default="out/lap_replyquiet.pt"); ap.add_argument("--reps", type=int, default=6); ap.add_argument("--seed", type=int, default=1); a = ap.parse_args(argv)
    rng = random.Random(a.seed); relay = find_relay()
    if relay is None: print("evolve: cannot find the relay folder (set CTM_RELAY); running with built-in mutations only", flush=True)
    res_dir = os.path.join(relay, "results", "evolve") if relay else os.path.join(os.getcwd(), "evolve_out"); pool_dir = os.path.join(relay, "data", "evolve_pool") if relay else None
    os.makedirs(res_dir, exist_ok=True); os.makedirs(os.path.join(os.getcwd(), "evo"), exist_ok=True); os.makedirs(os.path.join(os.getcwd(), "out"), exist_ok=True)
    base_path = os.path.join(relay, "data", "evolve_base_args.json") if relay else None
    base_args = json.load(open(base_path)) if base_path and os.path.isfile(base_path) else None
    if base_args is None: print("evolve: evolve_base_args.json missing", flush=True); return
    for a_ in ("--recipe", "--final_eval"):
        while a_ in base_args: i = base_args.index(a_); del base_args[i:i + 2]
    parent_src = SEED; hist = []; best_ever = None; best_fit_seen = -1.0
    sf = os.path.join(res_dir, "state.json")
    for gen in range(a.gens):
        if relay and os.path.isfile(os.path.join(relay, "data", "evolve_stop")): print("evolve: stop file found", flush=True); break
        pop = [("control", parent_src, "parent re-run (control)")] if gen == 0 else []                  # training is seeded and the judging noise is fixed, so the parent is measured ONCE (generation 0)
        if pool_dir and os.path.isdir(pool_dir):                                          # fresh mutants written by the LLM on the PC
            for f in sorted(os.listdir(pool_dir), key=lambda x: os.path.getmtime(os.path.join(pool_dir, x)), reverse=True):
                if f.endswith(".py") and len(pop) < a.k:
                    try:                                                              # a OneDrive file can be unreadable while offline: skip it, never die
                        src = open(os.path.join(pool_dir, f), encoding="utf8").read(); os.replace(os.path.join(pool_dir, f), os.path.join(pool_dir, f[:-3] + ".used"))
                    except OSError as ex: print(f"  pool file {f} unreadable ({ex}); skipped", flush=True); continue
                    pop.append((f"llm_{f[:-3]}", src, "local LLM mutant " + f))
        while len(pop) < a.k:                                                               # (generation 0: control + k-1 mutants; later: k mutants)
            s_, d_ = random_mutation(parent_src, rng); pop.append((f"rnd{len(pop)}", s_, d_))
        print(f"=== generation {gen}: {[(n, d) for n, _, d in pop]}", flush=True); results = []
        for vi, (nm, src, desc) in enumerate(pop):
            name = f"evo_g{gen}v{vi}"; rp = os.path.join(os.getcwd(), "evo", name + ".py"); open(rp, "w", encoding="utf8").write(src)
            shutil.copy(rp, os.path.join(res_dir, name + ".py"))
            ok, msg = check_recipe(rp)
            if not ok: res = dict(name=name, exact=0.0, match=0.0, fit=0.0, rc=-1, error="invalid recipe: " + msg)
            else: res = run_variant(name, rp, base_args, a.init, a.minutes, res_dir, a.reps, os.path.join(res_dir, name + ".log"), a.rates)
            res.update(origin=nm, desc=desc, gen=gen); results.append(res); hist.append(res)
            print(f"  {name} [{nm}] fit {res['fit']:.4f} (exact {res['exact']:.3f} match {res['match']:.3f}) rc {res['rc']}  {desc}", flush=True)
            with open(os.path.join(res_dir, "log.jsonl"), "a", encoding="utf8") as lf: lf.write(json.dumps(res) + "\n")
            try:                                                                          # keep only the winner's weights (OneDrive must not fill)
                ck = os.path.join(os.getcwd(), "out", name + ".pt")
                if res["fit"] > best_fit_seen and os.path.isfile(ck): best_fit_seen = res["fit"]; shutil.copy(ck, os.path.join(os.getcwd(), "out", "evo_best.pt.best"))   # the .best suffix makes the agent copy it back at once
                if os.path.isfile(ck): os.remove(ck)
                if os.path.isfile(ck + ".best"): os.remove(ck + ".best")
            except OSError: pass
        if gen == 0: parent_fit = results[0]["fit"]
        best = max(results, key=lambda r: r["fit"]); bsrc = pop[results.index(best)][1]
        adopt = best["origin"] != "control" and best["fit"] > parent_fit + 0.02
        print(f"  generation {gen}: parent fit {parent_fit:.4f}, best {best['name']} {best['fit']:.4f} -> {'ADOPT' if adopt else 'keep parent'}", flush=True)
        if adopt: parent_src = bsrc; parent_fit = best["fit"]
        json.dump(dict(gen=gen, parent_recipe=parent_src, parent_fit=parent_fit, best=best, history=hist[-40:]), open(sf, "w"), indent=1)
        open(os.path.join(res_dir, "best_recipe.py"), "w", encoding="utf8").write(parent_src)
        if relay: shutil.copy(os.path.join(res_dir, "best_recipe.py"), os.path.join(relay, "data", "evolve_parent.py"))
    print("evolve: done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
