"""How hard must it explore for tries to differ, without breaking the reply?  The reward run's sampling rule (draw the letter at its onset) on 'two facts, ask the first'."""
import sys, random
sys.path.insert(0, ".")
import torch, chat_fast as C
g = random.Random(12); COL = "red blue green yellow black white pink brown".split(); TH = "ball cup hat box bag book car bed chair door key shoe kite drum lamp sock".split()
TEMP = [1.0]; ON = [False]
def decide(self):
    top = int(self.logits.argmax(1))
    if not hasattr(self, "tp"): self.tp = C.QUIET; self.held = C.QUIET
    new = top != C.QUIET and top != self.tp; self.tp = top
    if new: self.held = int(torch.distributions.Categorical(logits=self.logits[0, :256] / TEMP[0]).sample()) if ON[0] else top
    c = C.QUIET if top == C.QUIET else self.held; letter = None
    if c != C.QUIET and c != self.prev: letter = chr(c); self.fb_c, self.fb_left, self.quiet = c, self.S, 0
    elif c == C.QUIET: self.quiet += 1
    self.prev = c; return letter
C.Runner.decide = decide
torch.manual_seed(0); chat = C.Chat(sys.argv[1], None, False)
P = [(g.sample(TH, 2), g.sample(COL, 2)) for _ in range(8)]
for temp in (0.7, 1.0):
    TEMP[0] = temp; right = differ = 0; eg = []
    for i, ((x, y), (c, d)) in enumerate(P):
        res = []
        for k in range(4):
            torch.manual_seed(900 + i); chat.r = C.Runner(chat.m, chat.sil, chat.r.S); ON[0] = False
            chat.ask(f"The {x} is {c}."); chat.ask(f"The {y} is {d}."); torch.manual_seed(5000 + 100 * i + k); ON[0] = True; out, _ = chat.ask(f"What color is the {x}?"); res.append(out)
        oks = [r == f"the {x} is {c}" for r in res]; right += sum(oks); differ += len(set(oks)) > 1
        if len(eg) < 3: eg.append(res[1])
    print(f"   temperature {temp}: right {right}/32 | questions where right and wrong tries both occur {differ}/8 | e.g. {eg}", flush=True)
chat.close()
