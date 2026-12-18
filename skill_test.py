"""Skill test: answers to practice-style exercises on operand combinations never practised (chat_synth8.held) vs. ones that were.
python skill_test.py <ckpt>   (typed text stands in for the heard sentence; hearing is tested elsewhere)"""
import sys, re, random, torch
import online, chat_synth8
clean = lambda s: re.sub(r"\s+", " ", re.sub(r"[^a-z' ]", " ", s.lower().replace("-", " "))).strip()


def run(ck, n_train=120, show=False):
    m, st = online.load(ck, "data_toy.pt")
    mel = torch.zeros(1, 1, st["mean"].shape[-1]) if hasattr(st["mean"], "shape") else torch.zeros(1, 1, 40)
    res = {}
    random.seed(1)
    for name, items in (("HELD-OUT", chat_synth8.held(1)), ("practised", random.sample(chat_synth8.gen(1), n_train))):
        per = {}
        for k, q, a in items:
            with torch.no_grad(): h = m.generate(mel, max_len=len(q) + len(a) + 12, text=clean(q).encode("latin1"))
            h = online.strip_echo(h) if getattr(m, "echo", False) else h
            h = h.split('.')[0].strip() + '.' if '.' in h else h.strip()           # judge the first sentence: the stop after the answer is a separate matter
            e = per.setdefault(k, [0, 0]); e[0] += h == a; e[1] += 1
            if show and h != a and e[1] < 4: print("   ", q, "->", h, "| want", a)
        res[name] = per
    for name, per in res.items():
        tot = sum(v[1] for v in per.values()); ok = sum(v[0] for v in per.values())
        print(f"{ck} {name:9s} exact {ok}/{tot} = {ok/tot:.2f}   " + " ".join(f"{k}={v[0]}/{v[1]}" for k, v in sorted(per.items())), flush=True)
    return res


if __name__ == "__main__":
    run(sys.argv[1], show="--show" in sys.argv)
