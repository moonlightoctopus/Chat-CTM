"""python build_cot_map.py [datasets...] -> cot_map.json   (SHOW YOUR WORK: arithmetic answers as a spoken count)
Sums, take-aways and doubles get their reply rewritten as the counting sequence that leads to the answer:
    'what is two plus three'      plain: 'five'                 -> 'three four five'     (count up from the first number, as many steps as the second)
    'take three away from seven'  plain: 'four'                 -> 'six five four'       (count down from the number you take away from)
    'double three'                plain: 'six'                  -> 'four five six'
A question with a zero step keeps the plain answer.  The last word is always the answer.  The map is keyed by the cleaned prompt text, so the audio is untouched
and every dataset (practice sets, tests, spliced) can be switched to the counting style by stream.py --cot cot_map.json."""
import json, re, sys, torch
import chat_synth8

NUMS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
clean = lambda s: re.sub(r"\s+", " ", re.sub(r"[^a-z' ]", " ", s.lower())).strip()


FMT = "count"     # --format count | tally | tally3  (evalout/toy_cot.py compares them)


def chain(k, ops, fmt=None):
    """count : 'three four five'                      (count up / down b steps from a: the net must silently know when to stop)
    tally : 'two three one four zero five'            (every step says the steps still LEFT, then the new value; it stops at 'zero'; last word = answer)
    tally3: 'three two four one five zero five'       (value, steps left, ... and the answer once more at the end; last word = answer)
    tally4: 'two plus three three two four one five zero five'   (the problem restated in a fixed form first, then tally3: every later step only needs the last words it said)"""
    fmt = fmt or FMT
    if k == "sum2": a, b = ops; val = lambda i: a + i
    elif k == "minus": a, b = ops; val = lambda i: a - i
    elif k == "double": (a,) = ops; b = a; val = lambda i: a + i
    else: return None
    ans = NUMS[val(b)]
    head = f"{NUMS[a]} plus {NUMS[b]}" if k == "sum2" else f"{NUMS[a]} minus {NUMS[b]}" if k == "minus" else f"double {NUMS[a]}"
    if fmt == "tally4": return head + " " + (" ".join(f"{NUMS[val(i)]} {NUMS[b - i]}" for i in range(1, b + 1)) + " " + ans if b else ans), ans
    if b == 0: return ans, ans                                              # no step to show: the plain answer
    if fmt == "count": text = " ".join(NUMS[val(i)] for i in range(1, b + 1))
    elif fmt == "tally": text = " ".join(f"{NUMS[b - i]} {NUMS[val(i)]}" for i in range(1, b + 1))
    elif fmt == "tally3": text = " ".join(f"{NUMS[val(i)]} {NUMS[b - i]}" for i in range(1, b + 1)) + " " + ans
    else: raise ValueError(fmt)
    return text, ans


def cores():
    out = {}
    for k, temps, rep, ops, fill in chat_synth8.items():
        if k not in ("sum2", "minus", "double"): continue
        c = chain(k, ops)
        for t in temps: out[clean(t.format(**fill))] = (k, ops, c)
    return out


LAST = {}


def cot_for(prompt_clean, plain_clean, core_list):
    q = " " + prompt_clean + " "
    best = None
    for core, (k, ops, c) in core_list:
        if (" " + core + " ") in q and (best is None or len(core) > len(best[0])): best = (core, k, ops, c)
    if best is None: return None
    _, k, ops, (text, ans) = best
    LAST['ops'] = [ops[0], ops[-1]] if k == 'sum2' or k == 'minus' else [ops[0], ops[0]]      # first and second number of the problem ('double a' -> a, a)
    return text if plain_clean == ans else None                    # only when the chain's answer is the plain reply (a sanity check on the match)


def build(paths, out="cot_map.json"):
    core_list = sorted(cores().items(), key=lambda kv: -len(kv[0])); res, stats, opsres = {}, {}, {}
    for p in paths:
        d = torch.load(p, map_location="cpu"); n = hit = 0
        for me in d["meta"]:
            pc = clean(me["prompt"]); n += 1
            if pc in res: hit += 1; continue
            r = cot_for(pc, clean(me["reply"]), core_list)
            if r is not None: res[pc] = r; opsres[pc] = LAST['ops']; hit += 1
        stats[p] = (n, hit); print(f"{p}: {hit} of {n} prompts rewritten ({len(res)} distinct so far)", flush=True)
    json.dump(res, open(out, "w")); print("wrote", out, len(res), "entries", flush=True)
    json.dump(opsres, open(out.replace(".json", "_ops.json"), "w")); print("wrote", out.replace(".json", "_ops.json"), len(opsres), "entries (first / second number of each problem)", flush=True); return res


if __name__ == "__main__":
    args = sys.argv[1:]; out = "cot_map.json"
    if "--format" in args: i = args.index("--format"); FMT = args[i + 1]; del args[i:i + 2]
    if "--out" in args: i = args.index("--out"); out = args[i + 1]; del args[i:i + 2]
    paths = args or ["data_p16r.pt", "data_p16u.pt", "data_p17r.pt", "data_p18.pt", "data_math.pt", "data_mathu.pt", "data_mathh.pt"]
    print("format", FMT, "->", out); build(paths, out)
