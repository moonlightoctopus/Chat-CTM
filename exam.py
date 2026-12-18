"""Exam: prompts that are NOT in any training set (different numbers / words / phrasings), spoken with the chat's voice.
   python exam.py build                 -> exam.pt (audio of ~100 new prompts + expected replies)
   python exam.py <ckpt> [--text]       -> exact-match and similarity per task type (--text feeds the true transcript, isolating the reply side)"""
import sys, os, random, difflib, re, torch
import data_pipeline as dp
import chat_synth5, chat_synth2
from chat_synth2 import NUM, cap, DAYS, CAPITALS, COLORS, SOUNDS

N = lambda k: NUM[k]
HERE = os.path.dirname(os.path.abspath(__file__))


def make_items(seed=123, per=8):
    """Prompts that are NOT in the base training set (chat_synth6 seed 0): other numbers / templates / paraphrases."""
    import chat_synth6
    train = {q for _, q, _ in chat_synth6.gen(0)}
    by = {}
    for k, q, a in chat_synth6.gen(seed):
        if q in train or k == "count": continue
        by.setdefault(k, []).append((k, q, a))
    out = []
    for k, items in sorted(by.items()): out += items[:per if k != "chat" else 4]
    return out


def build():
    items = make_items()
    import shutil; d = os.path.join(HERE, "pilot", "wav_exam"); shutil.rmtree(d, ignore_errors=True); os.makedirs(d, exist_ok=True)      # fresh folder: the synthesiser silently reuses files with the same name
    recs = [dict(id=f"e{i}", text=chat_synth2.speakable(q), voice="Microsoft David Desktop", rate=0) for i, (k, q, a) in enumerate(items)]
    dp.synth(recs, d, os.environ.get("EXAM_BACKEND", "sapi"))
    mels = [torch.from_numpy(dp.logmel(os.path.join(d, f"e{i}.wav"))) for i in range(len(items))]
    torch.save(dict(items=items, mels=mels), os.path.join(HERE, os.environ.get("EXAM_FILE", "exam.pt")))
    print(len(items), "exam prompts ->", "exam.pt")


def run(ckpt, text_mode=False, show=True, snap=False):
    import online
    m, st = online.load(ckpt, os.path.join(HERE, "data_toy.pt"), snap=snap)
    ex = torch.load(os.path.join(HERE, os.environ.get("EXAM_FILE", "exam.pt")))
    clean = lambda s: re.sub(r"\s+", " ", re.sub(r"[^a-z' ]", " ", s.lower())).strip()
    per = {}
    rows = []
    for (k, q, a), mel in zip(ex["items"], ex["mels"]):
        M = ((mel.float() - st["mean"]) / st["std"])[None]
        kw = dict(text=clean(chat_synth2.speakable(q)).encode("latin1")) if (text_mode and m.use_inner) else {}
        BEAM = int(os.environ.get('CTM_BEAM', '0')); ml = len(a) + (len(q) + 12 if getattr(m, 'echo', False) else 12)
        with torch.no_grad(): h = m.generate_beam(M, max_len=ml, beam=BEAM, alpha=float(os.environ.get('CTM_ALPHA', '0')), **kw) if BEAM > 1 else m.generate(M, max_len=ml, **kw)
        if getattr(m, 'echo', False): h = online.strip_echo(h)
        ok = h == a; sim = difflib.SequenceMatcher(None, h, a).ratio()
        e = per.setdefault(k, [0, 0, 0.0]); e[0] += ok; e[1] += 1; e[2] += sim
        rows.append((k, q, h, a, ok))
    tot = sum(e[1] for e in per.values())
    print(f"{ckpt}  exact {sum(e[0] for e in per.values())}/{tot} = {sum(e[0] for e in per.values())/tot:.2f}   sim {sum(e[2] for e in per.values())/tot:.2f}")
    for k, e in sorted(per.items()): print(f"   {k:9s} exact {e[0]}/{e[1]}  sim {e[2]/e[1]:.2f}")
    if show:
        for k, q, h, a, ok in rows[::6]: print(f"   [{'OK' if ok else '--'}] {q!r} -> {h.encode('ascii','replace').decode()!r}  (want {a!r})")
    return sum(e[0] for e in per.values()) / tot


if __name__ == "__main__":
    if sys.argv[1] == "--diag":
        import diag; diag.main()          # read-only Windows GPU diagnostics
    elif sys.argv[1] == "build": build()
    else: run(sys.argv[1], "--text" in sys.argv, snap="--snap" in sys.argv)
