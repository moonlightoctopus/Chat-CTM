"""Why does a model answer better on the training tests than in chat?  The same 24 familiar 'The X is C. What color is the X?' questions, through the
training-test path and through chat_fast, changing ONE thing at a time.  python evalout/probe_path.py model.pt"""
import sys, random
sys.path.insert(0, ".")
import torch, chat_fast as C
from stream import fitness_eval

X = "ball cup hat box bag book car bed chair door key shoe kite drum lamp sock".split(); K = "red blue green yellow black white pink brown".split()
g = random.Random(5); Q = [(f"The {x} is {c}. What color is the {x}?", f"the {x} is {c}") for x, c in ((g.choice(X), g.choice(K)) for _ in range(24))]
torch.manual_seed(0); chat = C.Chat(sys.argv[1], None, False); m, S, sil = chat.m, chat.r.S, chat.sil
mels = [chat.pool(chat.voice.mel(q, chat.st)) for q, _ in Q]

def via_chat(gap, noise, after_voice=6):
    n = 0
    for (q, a), mel in zip(Q, mels):
        r = C.Runner(m, sil, S); r.noise = lambda k: sil.expand(k, -1) + noise * torch.randn(k, sil.shape[-1])
        with torch.inference_mode():
            r.listen(torch.cat([r.noise(gap), mel, r.noise(after_voice)])); out, started, steps = "", False, 0; letter = r.decide()
            while True:
                if letter: out += letter; started = True
                if (started and r.quiet > C.STOP // chat.stride) or (not started and steps > (chat.LAT + 60) // chat.stride) or steps > 200: break
                letter = r.tick(r.noise(1)[0]); steps += 1
        n += out == a
    return n

items = [(mel, a, q) for (q, a), mel in zip(Q, mels)]
print(f"{sys.argv[1]} (of {len(Q)})", flush=True)
torch.manual_seed(1); ex, _ = fitness_eval(m, items, sil[None], "cpu", reps=1); print(f"   training-test path, chat recordings: {round(ex * len(Q))}", flush=True)
for gap, noise, tail, label in ((60, 0.3, 6, "chat as it is (60 quiet, noise .3, 6 after)"), (2, 0.3, 6, "no quiet before"), (60, 0.0, 6, "no noise"), (20, 0.3, 6, "20 quiet before"), (60, 0.3, 0, "nothing after the voice"), (60, 0.3, 20, "20 after the voice")):
    torch.manual_seed(1); print(f"   {label:46} {via_chat(gap, noise, tail)}", flush=True)
chat.close()
