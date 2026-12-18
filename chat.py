"""Talk to a trained CTM.  Your text is spoken by a TTS voice; the network only hears the sound and replies in text.
    python chat.py ctm.pt                       # self-contained checkpoint
    python chat.py ctm_cur.pt data_toy.pt       # older checkpoint (needs the data file for normalisation stats)
    python chat.py ctm.pt --say "Hi!" --say "What is 2+2?"
Add --learn to teach it as you chat (experimental): after each reply, type the reply it should have given and it learns
from that right away; '+' means "good reply, keep it"; Enter skips; /sleep keeps the big changes and erases the small."""
import argparse, time
import torch
import online

ap = argparse.ArgumentParser()
ap.add_argument("ckpt"); ap.add_argument("data", nargs="?", default=None, help="only needed for old checkpoints")
ap.add_argument("--say", action="append", default=[])
ap.add_argument("--backend", default="sapi"); ap.add_argument("--voice", default="Microsoft David Desktop")
ap.add_argument("--rate", type=int, default=0)
ap.add_argument("--learn", action="store_true")
ap.add_argument("--lam", type=float, default=0.2, help="elasticity: how strongly learned changes are pulled back")
ap.add_argument("--save", default=None, help="with --learn: write the learned output weights here when you quit")
a = ap.parse_args()

m, st = online.load(a.ckpt, a.data)
learner = online.Learner(m, lam=a.lam) if a.learn else None


def hear(q):
    return online.hear(q, st, a.backend, a.voice, a.rate)


def turn(q):
    t0 = time.time()
    mel = hear(q)
    r = online.reply(m, mel)
    return mel, r, mel.shape[1], time.time() - t0


if a.say:
    for q in a.say:
        mel, r, frames, dt = turn(q)
        hrd = f"   [it understood: {m.last_heard.removesuffix(' =')!r}]" if getattr(m, "use_inner", False) else ""
        print(f"you (spoken, {frames*10/1000:.1f}s of audio): {q}\nctm: {r}{hrd}\n")
else:
    print("type a message (empty line to quit)" + ("; after each reply: type the right reply to teach it, + to approve, Enter to skip" if a.learn else ""))
    while True:
        q = input("you> ").strip()
        if q == "/sleep" and learner:
            print(f"   (sleep: kept the biggest {learner.sleep():.0%} of what I learned, erased the rest)"); continue
        if not q: break
        mel, r, frames, dt = turn(q)
        hrd = f", it understood: {m.last_heard.removesuffix(' =')!r}" if getattr(m, "use_inner", False) else ""
        print(f"ctm> {r}    [heard {frames*10/1000:.1f}s of audio, {dt:.1f}s{hrd}]")
        if learner:
            fb = input("teach> ").strip()
            if fb == "+":
                learner.approve(mel, r); print("   (noted - I will remember that one)")
            elif fb:
                steps = learner.teach(mel, fb, check=lambda: online.reply(m, mel) == fb)
                print(f"   (learned in {steps} steps) now: {online.reply(m, mel)}")
    if learner and a.save:
        torch.save([p.detach() for p in learner.params], a.save); print("saved", a.save)
