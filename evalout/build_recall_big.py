"""A much bigger recall test (same held-out combinations as data_recall_test.pt, 900 conversations, 150 of EACH kind of question; repeats of a sentence get another voice setting).
python evalout/build_recall_big.py  ->  data_recall_testbig.pt   (CPU only)"""
import random, sys
sys.path.insert(0, ".")
import torch, build_recall as b

if __name__ == "__main__":
    _, far = b.u2.vocab(); banned = set(far)
    g = random.Random(123)
    kind = lambda q: q if q in ("what is my name?", "what do i like?", "what do i have?") else "my" if q.startswith("what color is my") else "the" if q.startswith("what color is the") else "who"
    want = {k: 150 for k in ("what is my name?", "what do i like?", "what do i have?", "my", "the", "who")}; test = []
    while any(want.values()):                                               # equal numbers of each kind of question
        x = b.pair(g, True, banned); k = kind(x[1])
        if want[k]: want[k] -= 1; test.append(x)
    g.shuffle(test)
    flat = [it for told, asked, answer in test for it in ((told, "okay"), (asked, answer))]
    b.u.render(flat, "recall_testbig", 6, torch.load("data_p17r.pt")["stats"])
    print("unique conversations:", len(set(test)))
