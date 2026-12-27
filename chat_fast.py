"""Fast chat with an always-on model.   python chat_fast.py pilot/pipes4_final.pt [--spont 0.03] [--alwayson] [--cli] [--feedback [N]] [--use_solve | --solve]
A window opens: the conversation is the big pane, and you type in the SEPARATE box at the bottom (Enter sends; you can send the next question right away).
--cli = plain terminal instead of the window.
--use_solve = each question is solved in one pass instead of moment by moment (solve.py).  --solve = only compare the two on this model and quit.
Without --alwayson the brain only computes while it answers you (fastest, quiet between questions).
With --alwayson the brain RUNS CONSTANTLY:
- A background loop steps the brain 100 moments a second whether or not you type (room noise in its ear, spontaneous firing on); if it says something
  on its own it is shown as 'ctm (unprompted)> ...'.
- A question is spoken with a Piper voice that stays loaded, run through the brain in ONE parallel pass (it is known in advance); then the reply is run
  moment by moment and stops when it ends; then the background loop carries on.  ':status' shows how long it has been running.
With --feedback every reply is fed straight back to it as the next prompt (spoken by the same Piper voice), so one line from you starts a chain it
continues on its own.  --feedback N stops after N fed-back rounds; plain --feedback goes on until it says nothing, you type a new line (or ':stop')
in the window, or you press Ctrl+C in the terminal."""
import sys, os, re, time, json, threading, tempfile, subprocess, torch, torch.nn.functional as F
import data_pipeline as dp, online, solve
from stream import build, QUIET
from ca import NONE

STOP = int(os.environ.get('CHAT_STOP', 20)); NT = int(os.environ.get('CHAT_THREADS', 4))
GAP = int(os.environ.get('CHAT_GAP', 60)); AFTER = int(os.environ.get('CHAT_AFTER', 100))      # quiet moments before each question / after each reply (the brain simply idles through them)
SOLVE = "--use_solve" in sys.argv                                                                 # solve each question in one pass (solve.py); exams see the flag too
GAIN = float(os.environ.get('CHAT_GAIN', 0.0))                                                  # loudness change of the question in natural-log power (0.69 = +3 dB); for robustness tests
NOISE = float(os.environ.get('CHAT_NOISE', 0.3))                                               # size of the room noise it hears between and around sounds (0 = silence)
PAUSE = float(os.environ.get('CHAT_FEEDBACK_PAUSE', 1.0))                                       # seconds between a reply and feeding it back (so you can read along / cut in)


def feedback_rounds(argv):
    """0 = off, N = at most N fed-back rounds per line you type, -1 = no limit"""
    if "--feedback" not in argv: return 0
    i = argv.index("--feedback")
    return int(argv[i + 1]) if i + 1 < len(argv) and argv[i + 1].isdigit() else -1


RATINGS = os.environ.get("CHAT_RATINGS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "ratings"))   # where your scores are kept, one .jsonl per model


def as_prompt(reply):
    """its reply, tidied so the voice can say it; None if there is nothing to say"""
    s = " ".join("".join(c if c.isprintable() else " " for c in reply).split())
    return s if re.search(r"[A-Za-z0-9]", s) else None


def one_breath(s):
    """a capital after a full stop makes the voice start a new sentence with a long pause; all the several-sentence practice was lower case"""
    return re.sub(r"(?<=[.!?] )[A-Z](?![A-Z])", lambda m: m.group().lower(), s)


class Voice:
    def __init__(self):
        py = os.environ.get("PIPER_PY", os.path.join(os.path.expanduser("~"), "venv_piper", "Scripts", "python.exe"))
        self.dir = tempfile.mkdtemp(); self.n = 0
        own_group = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)                # Ctrl+C (used to stop a feedback chain) must not kill the voice
        self.p = subprocess.Popen([py, os.path.join(os.path.dirname(os.path.abspath(__file__)), "piper_server.py"), self.dir], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf8", bufsize=1, creationflags=own_group)
        self._wait("ready")

    def _wait(self, want):
        while True:
            line = self.p.stdout.readline()
            if not line: raise RuntimeError("the Piper voice process stopped")
            if line.strip() == want: return

    def mel(self, text, st):
        self.n += 1; uid = f"q{self.n}"; self.p.stdin.write(f"{uid}\t{one_breath(online.speakable(text))}\n"); self.p.stdin.flush()
        self._wait("ok " + uid)
        return (torch.from_numpy(dp.logmel(os.path.join(self.dir, uid + ".wav"))) + GAIN - st["mean"]) / st["std"]


class Runner:
    """The running brain: its state, what it is saying, and the efference copy of its own letters."""
    def __init__(self, m, sil, S):
        self.m, self.sil, self.S = m, sil, S; self.state = m.zero_state(1, sil[None]); self.logits = m.speak_logits(self.state[0]) if not hasattr(m, "_chunk") else None
        self.fb_c, self.fb_left, self.prev, self.quiet, self.moments = NONE, 0, QUIET, 0, 0
        self.parallel = hasattr(m, "_chunk") and all(r == 1 for r in getattr(m, "rates", [1])) and not getattr(m, "motor_n", 0) and getattr(m, "td_in", None) is None
        if self.parallel: self.hs = [torch.zeros(1, m.C, m.G, m.G, m.G) for _ in range(m.L)]

    def noise(self, n): return self.sil.expand(n, -1) + NOISE * torch.randn(n, self.sil.shape[-1])

    def decide(self):                                    # what is it saying right now? returns a letter when a new one starts
        c = int(self.logits.argmax(1)); letter = None
        if c != QUIET and c != self.prev: letter = chr(c); self.fb_c, self.fb_left, self.quiet = c, self.S, 0
        elif c == QUIET: self.quiet += 1
        self.prev = c; return letter

    def tick(self, frame):                               # one moment: hear `frame`, hear its own last letter, decide
        fb = torch.full((1,), self.fb_c if self.fb_left > 0 else NONE); self.fb_left -= 1
        self.state = self.m.step(self.state[0], self.state[1], frame[None], fb); self.logits = self.m.speak_logits(self.state[0]); self.moments += 1
        return self.decide()

    def listen(self, frames):                            # a whole known stretch of sound (nobody is speaking back): one parallel pass for pipes, else moment by moment
        if SOLVE and solve.usable(self.m):
            self.state = solve.listen(self.m, self.state, frames); self.logits = self.m.speak_logits(self.state[0]); self.moments += len(frames)
        elif self.parallel:
            top, _, *self.hs = self.m._chunk(frames[None], torch.full((1, len(frames)), NONE, dtype=torch.long), *self.hs)
            self.state = ((self.hs, None, 0), None); self.logits = self.m.mouth(top[:, -1]); self.moments += len(frames)
        else:
            for f in frames: self.state = self.m.step(self.state[0], self.state[1], f[None], torch.full((1,), NONE)); self.moments += 1
            self.logits = self.m.speak_logits(self.state[0])



SPELL = True        # spell.py corrects words that are not words (display only: the model itself keeps what it wrote); --nospell turns it off


def spoken(line):
    """typed symbols as a person would read them aloud ('2*2' -> '2 times 2'): the model only hears"""
    for sym, word in (("*", "times"), ("×", "times"), ("+", "plus"), ("=", "is")): line = re.sub(rf"(?<=[0-9a-z]) ?{re.escape(sym)} ?(?=[0-9a-z])", f" {word} ", line)
    return line


def _nice(out):
    """what is shown: spelling corrected; arithmetic answers are spoken as working (the problem, then value / steps left ...): show the answer (the LAST word) after it"""
    shown = out
    if SPELL:
        try:
            import spell; shown = spell.fix(out)
        except Exception as e: shown = out; print(f"(spell correct off: {e})", flush=True)
    w = shown.split()
    if len(w) >= 4 and (w[1] in ("plus", "minus") or w[0] == "double") and all(x.isalpha() for x in w): return f"{shown}    => {w[-1]}"
    return shown if shown == out else f"{shown}    (it wrote: {out})"

class Chat:
    def __init__(self, path, spont_arg, alwayson):
        ck = torch.load(path, map_location="cpu"); cfg = ck["cfg"]; self.st = ck["stats"]
        self.spont = spont_arg if spont_arg is not None else cfg.get("spont", 0.0)
        m = build(dict(cfg, spont=self.spont)); m.load_state_dict(ck["model"]); m.eval(); m.begin(); self.m = m
        self.stride = cfg.get("stride", 1); S = 4 if self.stride == 1 else max(2, 4 // self.stride); self.LAT = 24 // self.stride
        self.sil = ((self.st["floor"] - self.st["mean"]) / self.st["std"]); m.silence.copy_(self.sil)
        k = self.stride; self.pool = (lambda x: F.avg_pool1d(x.T[None], k, k, ceil_mode=True)[0].T) if k > 1 else (lambda x: x)
        self.voice = Voice(); self.r = Runner(m, self.sil, S); self.lock = threading.Lock(); self.waiting = 0
        self.stop = threading.Event(); self.t_start = time.time(); self.alwayson = alwayson; self.on_letter = None; self.feedback = 0
        self.path = path; self.last = None; self.rated = False; self.hist = []
        torch.set_num_threads(1); self.moment_s = 0.01 * self.stride
        if alwayson: threading.Thread(target=self._idle, daemon=True).start()

    def _idle(self):                                                           # the brain keeps running: room noise in, spontaneous firing, speech out if it wants
        nxt = time.time(); r = self.r
        while not self.stop.is_set():
            if self.waiting: time.sleep(0.002); nxt = time.time(); continue    # a question is waiting for the brain: let it go first (a plain Lock lets this loop starve it)
            with self.lock, torch.no_grad():
                q = r.quiet; letter = r.tick(r.noise(1)[0])
            if letter and self.on_letter: self.on_letter(letter, q > 150)
            nxt += self.moment_s; d = nxt - time.time()
            if d > 0: time.sleep(d)
            else:
                time.sleep(0)                                                  # always yield, even when behind
                if d < -1.0: nxt = time.time()

    def status(self):
        up = time.time() - self.t_start; r = self.r
        return f"{'always-on' if self.alwayson else 'on-demand'} | up {up:.0f}s | {r.moments} moments run ({r.moments / max(up, 1e-9):.0f}/s; real time = {1 / self.moment_s:.0f}/s) | spontaneous firing {self.spont}"

    def ask(self, line, seed=None):
        r = self.r; self.waiting += 1; seed = int(torch.randint(0, 2 ** 31 - 1, (1,))) if seed is None else seed
        try: self.lock.acquire()
        finally: self.waiting -= 1                                  # (also if Ctrl+C arrives while waiting for the brain)
        try:
            with torch.no_grad():
                torch.manual_seed(seed)                                         # the room noise it hears is drawn from this seed, kept with a score so the reply can be replayed exactly
                T0 = time.time(); torch.set_num_threads(NT); mel = self.pool(self.voice.mel(line, self.st)); T1 = time.time()
                r.listen(torch.cat([r.noise(max(2, GAP // self.stride)), mel, r.noise(6)])); T2 = time.time()
                torch.set_num_threads(1); out, started, steps = "", False, 0; letter = r.decide()
                while True:
                    if letter: out += letter; started = True
                    if (started and r.quiet > STOP // self.stride) or (not started and steps > (self.LAT + 60) // self.stride) or steps > 700: break
                    letter = r.tick(r.noise(1)[0]); steps += 1
                T3 = time.time()
                if AFTER > 0: torch.set_num_threads(NT); r.listen(r.noise(AFTER // self.stride)); torch.set_num_threads(1)
        finally: self.lock.release()
        self.last = (line, out); self.rated = False; self.hist.append((line, out, seed))
        return out, f"voice {T1-T0:.2f}s | question {len(mel)} moments in {T2-T1:.2f}s | reply {steps} moments in {T3-T2:.2f}s | total {T3-T0:.2f}s"

    def rate(self, score):
        """YOUR score for its last reply, -10 (awful) to +10 (great): kept in ratings/<model>.jsonl with the question and the reply, for it to learn from later.
        Returns a line to show.  A score comes from outside the model, so it cannot give itself a good one."""
        try: score = int(str(score).strip().lstrip("+"))
        except ValueError: return "a score is a whole number from -10 to 10"
        if not -10 <= score <= 10: return "a score is a whole number from -10 to 10"
        if self.last is None: return "nothing to score yet: ask it something first"
        os.makedirs(RATINGS, exist_ok=True)
        with open(os.path.join(RATINGS, os.path.splitext(os.path.basename(self.path))[0] + ".jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), model=os.path.basename(self.path), you=self.last[0], reply=self.last[1], score=score, rescored=self.rated, seed=self.hist[-1][2], history=[list(h) for h in self.hist[:-1][-6:]])) + "\n")
        again, self.rated = self.rated, True
        return f"scored {score:+d} for: {_nice(self.last[1])!r}" + (" (replaces your earlier score for this reply)" if again else "")

    def close(self):
        self.stop.set()
        try: self.voice.p.terminate()
        except Exception: pass


def run_cli(chat):
    chat.on_letter = lambda l, nl: (sys.stdout.write(("\nctm (unprompted)> " if nl else "") + l), sys.stdout.flush())
    print("ALWAYS-ON: the brain keeps running between your questions." if chat.alwayson else "on-demand: the brain only computes while it answers (add --alwayson to keep it running constantly).", "Type a question; ':status' shows its uptime; empty line quits.", flush=True)
    print("Score its last reply with  :score N  (N from -10 to 10); the scores are kept in ratings/.", flush=True)
    if chat.feedback: print("FEEDBACK is on: each reply is fed back to it as the next prompt (" + (f"{chat.feedback} rounds" if chat.feedback > 0 else "no limit, Ctrl+C stops the chain") + ").", flush=True)
    while True:
        try: line = spoken(input("you> ").strip())
        except (EOFError, KeyboardInterrupt): break
        if not line: break
        if line == ":status": print("     " + chat.status()); continue
        if line.startswith(":score"): print("     " + chat.rate(line[6:]), flush=True); continue
        try:
            out, info = chat.ask(line); print(f"ctm> {_nice(out)}\n     [{info}]", flush=True)
            n = 0
            while chat.feedback and (chat.feedback < 0 or n < chat.feedback):
                nxt = as_prompt(out)
                if nxt is None: print("     (it said nothing to feed back - chain ends)", flush=True); break
                time.sleep(PAUSE); n += 1; print(f"fed back> {nxt}", flush=True)
                out, info = chat.ask(nxt); print(f"ctm> {_nice(out)}\n     [{info}]", flush=True)
        except KeyboardInterrupt: print("\n     (stopped)", flush=True)
    chat.close()


def run_gui(chat, selftest=None):
    import tkinter as tk, queue
    root = tk.Tk(); root.title("ChatCTM - always-on brain" if chat.alwayson else "ChatCTM"); root.geometry("820x600"); root.configure(bg="#14181d")
    log = tk.Text(root, state="disabled", wrap="word", font=("Consolas", 12), bg="#14181d", fg="#e8e8e8", relief="flat", padx=12, pady=10, spacing3=4)
    sb = tk.Scrollbar(root, command=log.yview); log.configure(yscrollcommand=sb.set)
    tags = dict(you=dict(foreground="#7cb7ff"), ctm=dict(foreground="#8be28b", font=("Consolas", 13, "bold")), unp=dict(foreground="#9a9a9a", font=("Consolas", 12, "italic")),
                info=dict(foreground="#6b7480", font=("Consolas", 9)), sys=dict(foreground="#c9b36a"), back=dict(foreground="#c79bf2"))
    for tag, kw in tags.items(): log.tag_configure(tag, **kw)
    status = tk.Label(root, anchor="w", font=("Consolas", 9), bg="#1d232a", fg="#9aa5b1", padx=10)
    box = tk.Frame(root, bg="#1d232a"); tk.Label(box, text="you>", font=("Consolas", 13, "bold"), bg="#1d232a", fg="#7cb7ff").pack(side="left", padx=(10, 4))
    entry = tk.Entry(box, font=("Consolas", 13), bg="#232b34", fg="#ffffff", insertbackground="#ffffff", relief="flat"); entry.pack(side="left", fill="x", expand=True, ipady=6, padx=(0, 10), pady=8)
    rating = tk.Frame(root, bg="#1d232a"); tk.Label(rating, text="score its last reply", font=("Consolas", 10), bg="#1d232a", fg="#9aa5b1").pack(side="left", padx=(10, 6))
    scale = tk.Scale(rating, from_=-10, to=10, orient="horizontal", length=330, bg="#1d232a", fg="#e8e8e8", troughcolor="#232b34", highlightthickness=0); scale.set(0); scale.pack(side="left")
    box.pack(side="bottom", fill="x"); status.pack(side="bottom", fill="x"); rating.pack(side="bottom", fill="x"); sb.pack(side="right", fill="y"); log.pack(side="left", fill="both", expand=True)
    ui, work = queue.Queue(), queue.Queue(); state = dict(unp=False, answered=0, busy=False)

    def put(text, tag):
        log.configure(state="normal"); log.insert("end", text, tag); log.configure(state="disabled"); log.see("end")

    def poll():
        try:
            while True:
                kind, a = ui.get_nowait()
                if kind == "unp":
                    letter, newline = a
                    if newline or not state["unp"]: put("\nctm (unprompted)> ", "unp")
                    put(letter, "unp"); state["unp"] = True
                else:
                    if state["unp"]: put("\n", "unp"); state["unp"] = False
                    if kind == "you": put(f"\nyou> {a}\n", "you")
                    elif kind == "back": put(f"fed back> {a}\n", "back")
                    elif kind == "ctm": put(f"ctm> {_nice(a)}\n", "ctm"); state["answered"] += 1
                    elif kind == "info": put(f"      [{a}]\n", "info")
                    elif kind == "sys": put(f"{a}\n", "sys")
        except queue.Empty: pass
        status.configure(text=chat.status() + (f" | {work.qsize()} waiting" if work.qsize() else "")); root.after(40, poll)

    def answer(line):
        out, info = chat.ask(line); ui.put(("ctm", out)); ui.put(("info", info)); return out

    def worker():
        while True:
            line = work.get()
            if line is None: break
            if line == ":stop": continue                                        # its only job was to be in the queue: that ends a feedback chain
            state["busy"] = True; out = answer(line); n = 0
            while chat.feedback and (chat.feedback < 0 or n < chat.feedback):   # feed its reply back as the next prompt
                nxt = as_prompt(out)
                if nxt is None: ui.put(("sys", "(it said nothing to feed back - chain ends)")); break
                time.sleep(PAUSE)
                if not work.empty(): break                                      # a new line from you takes over
                n += 1; ui.put(("back", nxt)); out = answer(nxt)
            state["busy"] = False

    def score_it():
        ui.put(("sys", "      " + chat.rate(scale.get()))); scale.set(0)

    tk.Button(rating, text="send score", command=score_it, bg="#2b3540", fg="#ffffff", relief="flat", padx=10).pack(side="left", padx=8)

    def send(_=None):
        line = spoken(entry.get().strip()); entry.delete(0, "end")
        if not line: return
        ui.put(("you", line))
        if line == ":status": ui.put(("sys", chat.status()))
        elif line.startswith(":score"): ui.put(("sys", "      " + chat.rate(line[6:])))
        else: work.put(line)

    chat.on_letter = lambda l, nl: ui.put(("unp", (l, nl)))
    entry.bind("<Return>", send); threading.Thread(target=worker, daemon=True).start()
    put("The brain " + ("keeps running between your questions (always-on).  " if chat.alwayson else "runs only while it answers (add --alwayson to keep it running).  ") + "Type below and press Enter; you can send the next question right away.\n" + ("FEEDBACK is on: each reply is fed back to it as the next prompt (" + (f"{chat.feedback} rounds" if chat.feedback > 0 else "no limit") + "); type a new line, or ':stop', to cut in.\n" if chat.feedback else ""), "sys")
    entry.focus_set(); poll()

    def bye(): work.put(None); chat.close(); root.destroy()
    root.protocol("WM_DELETE_WINDOW", bye)
    if selftest:                                                                 # hidden window: type the questions into the box one after another, then print the conversation
        root.withdraw(); qs = selftest.split("|"); n = len(qs)

        def feed(i=0):
            if i < n: entry.insert(0, qs[i]); send(); root.after(int(os.environ.get('CHAT_FEED_MS', 150)), feed, i + 1)

        def done():
            if state["answered"] >= n and work.empty() and not state["busy"] and ui.empty(): print(log.get("1.0", "end")); bye()
            else: root.after(300, done)
        root.after(300, feed); root.after(1000, done)
    root.mainloop()


def main():
    a = sys.argv
    if "--solve" in a: return solve.check(a[1])                 # try the one-pass solution on this model: time and agreement, then quit
    spont = float(a[a.index("--spont") + 1]) if "--spont" in a else None
    print("loading the model and the voice ...", flush=True)
    global SPELL; SPELL = "--nospell" not in a
    chat = Chat(a[1], spont, "--alwayson" in a); chat.feedback = feedback_rounds(a)
    if "--selftest" in a: return run_gui(chat, a[a.index("--selftest") + 1])
    if "--cli" in a or not sys.stdin.isatty(): return run_cli(chat)
    run_gui(chat)


if __name__ == "__main__":
    main()
