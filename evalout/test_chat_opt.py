"""Compare chat_fast.py with chat_fast_optimized.py: same answers (no random noise, same recordings) and time per question.
python evalout/test_chat_opt.py model.pt [rounds]"""
import os, sys, time, statistics
sys.path.insert(0, ".")
import torch, chat_fast as A, chat_fast_optimized as B

LINES = ["The ball is red. What color is the ball?", "The box is green.", "What color is the box?", "My name is June.", "What is my name?", "What is two plus three?"]
path = sys.argv[1]; rounds = int(sys.argv[2]) if len(sys.argv) > 2 else 3
voice = A.Voice(); mels = {}; speak = A.Voice.mel
def mel(self, text, st):
    if text not in mels: mels[text] = speak(voice, text, st)
    return mels[text].clone()
A.Voice.mel = B.Voice.mel = mel
quiet = lambda self, n: self.sil.expand(n, -1).clone()

def run(mod, noisy):
    old = mod.Runner.noise
    if not noisy: mod.Runner.noise = quiet
    torch.manual_seed(0); chat = mod.Chat(path, 0.0, False); out, times = [], []
    for r in range(rounds):
        chat.r = mod.Runner(chat.m, chat.sil, chat.r.S)
        for line in LINES:
            t = time.perf_counter(); said, _ = chat.ask(line); times.append(time.perf_counter() - t); out.append(said)
    info = (chat.r.parallel, getattr(chat.r, "live_fn", None) is not None)
    chat.close(); mod.Runner.noise = old
    return out, times, info

run(A, False)                                                                  # fills the recordings and warms up
b, tb, info = run(B, False); a, ta, _ = run(A, False)
print(f"{path}: one-pass path {info[0]}, compiled live step in use {info[1]}")
print(f"   same answers with the noise taken out: {sum(x == y for x, y in zip(a, b))} of {len(a)}")
for x, y, l in list(zip(a, b, LINES * rounds))[:len(LINES)]: print(f"      {l[:44]:44} now {x!r:28} yours {y!r}")
print(f"   seconds per question, middle value: now {statistics.median(ta):.3f} | yours {statistics.median(tb):.3f} | total now {sum(ta):.1f} | yours {sum(tb):.1f}")
if info[1]:
    os.environ["CHAT_LIVE_COMPILE"] = "0"; c, tc, info2 = run(B, False); del os.environ["CHAT_LIVE_COMPILE"]
    print(f"   yours with compiling switched off: same answers {sum(x == y for x, y in zip(a, c))} of {len(a)} | e.g. {c[:len(LINES)]}")
