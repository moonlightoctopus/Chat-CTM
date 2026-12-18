import torch, re, collections, json
C = "red|blue|green|yellow|black|white|pink|brown"; seen = collections.Counter()
for n in ("data_und.pt", "data_und2.pt", "data_und_words.pt", "data_und3.pt"):
    for m in torch.load(n, map_location="cpu")["meta"]:
        for w in set(re.findall(rf"\b(?:the|my) ([a-z]+) is (?:{C})\b", m["prompt"])): seen[w] += 1
json.dump(seen, open("evalout/words_seen.json", "w"))
for lo, hi in ((1, 2), (3, 5), (6, 15), (16, 60), (61, 10**9)):
    w = [k for k, v in seen.items() if lo <= v <= hi]; print(f"practised {lo}-{hi if hi < 10**9 else ''} times: {len(w)} words, e.g. {sorted(w)[:6]}")
print("distinct words:", len(seen))
