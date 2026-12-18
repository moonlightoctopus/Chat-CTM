"""YES/NO with the looked-up fact spoken first (2026-12-07): "the sky is blue. is the sky red?" -> "blue no".
Looking the value up is a skill it already has (colour questions ~.9) and the looking aid can guide it; yes/no alone stayed at "no" (familiar yes .27).
python build_cot_yn.py  ->  cot_map_t4y.json = cot_map_t4r.json (arithmetic) + one entry per yes/no sentence in the practice and test files."""
import json, re, torch

clean = lambda s: re.sub(r"\s+", " ", re.sub(r"[^a-z' ]", " ", s.lower())).strip()


def value(p):
    """the heard value of the thing/person asked about"""
    m = re.search(r"^(.*) is the (\S+) (\S+)$", p)
    if m and " is " in m.group(1): return dict(re.findall(r"\bthe (\S+) is (\S+)", m.group(1))).get(m.group(2))
    m = re.search(r"^(.*) does (\S+) have a (\S+)$", p)
    if m: return dict(re.findall(r"(\S+) has a (\S+)", m.group(1))).get(m.group(2))
    return None


if __name__ == "__main__":
    out = json.load(open("cot_map_t4r.json")); n0 = len(out)
    for path in ("data_und.pt", "data_und2.pt", "data_und_yn.pt", "data_und_faryn.pt"):
        d = torch.load(path); yn = [(clean(me["prompt"]), me["reply"]) for me in d["meta"] if me["reply"] in ("yes", "no")]
        bad = 0
        for p, r in yn:
            v = value(p)
            if v is None: bad += 1; continue
            assert (p.split()[-1] == v) == (r == "yes"), (p, v, r)           # yes exactly when the asked word IS the heard value
            out[p] = f"{v} {r}"
        print(path, len(yn), "yes/no sentences,", bad, "not parsed")
    json.dump(out, open("cot_map_t4y.json", "w"))
    print("cot_map_t4y.json:", len(out) - n0, "yes/no entries added to", n0)
