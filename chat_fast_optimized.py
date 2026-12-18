"""Fast chat with an always-on model.   python chat_fast.py pilot/pipes4_final.pt [--spont 0.03] [--alwayson] [--cli] [--feedback [N]]
A window opens: the conversation is the big pane, and you type in the SEPARATE box at the bottom (Enter sends; you can send the next question right away).
--cli = plain terminal instead of the window.
Without --alwayson the brain only computes while it answers you (fastest, quiet between questions).
With --alwayson the brain RUNS CONSTANTLY:
- A background loop steps the brain 100 moments a second whether or not you type (room noise in its ear, spontaneous firing on); if it says something
  on its own it is shown as 'ctm (unprompted)> ...'.
- A question is spoken with a Piper voice that stays loaded, run through the brain in ONE parallel pass (it is known in advance); then the reply is run
  moment by moment and stops when it ends; then the background loop carries on.  ':status' shows how long it has been running.
With --feedback every reply is fed straight back to it as the next prompt (spoken by the same Piper voice), so one line from you starts a chain it
continues on its own.  --feedback N stops after N fed-back rounds; plain --feedback goes on until it says nothing, you type a new line (or ':stop')
in the window, or you press Ctrl+C in the terminal."""
import sys, os, re, time, threading, tempfile, subprocess, torch, torch.nn.functional as F
import data_pipeline as dp, online
from stream import build, QUIET
from ca import NONE

STOP = int(os.environ.get('CHAT_STOP', 20)); NT = int(os.environ.get('CHAT_THREADS', 4))
GAP = int(os.environ.get('CHAT_GAP', 60)); AFTER = int(os.environ.get('CHAT_AFTER', 100))      # quiet moments before each question / after each reply (the brain simply idles through them)
PAUSE = float(os.environ.get('CHAT_FEEDBACK_PAUSE', 1.0))                                       # seconds between a reply and feeding it back (so you can read along / cut in)


def feedback_rounds(argv):
    """0 = off, N = at most N fed-back rounds per line you type, -1 = no limit"""
    if "--feedback" not in argv: return 0
    i = argv.index("--feedback")
    return int(argv[i + 1]) if i + 1 < len(argv) and argv[i + 1].isdigit() else -1


def as_prompt(reply):
    """its reply, tidied so the voice can say it; None if there is nothing to say"""
    s = " ".join("".join(c if c.isprintable() else " " for c in reply).split())
    return s if re.search(r"[A-Za-z0-9]", s) else None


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
        self.n += 1; uid = f"q{self.n}"; self.p.stdin.write(f"{uid}\t{online.speakable(text)}\n"); self.p.stdin.flush()
        self._wait("ok " + uid)
        return (torch.from_numpy(dp.logmel(os.path.join(self.dir, uid + ".wav"))) - st["mean"]) / st["std"]


class Runner:
    """The running brain. Uses StreamPipe's traced/frozen one-moment path when available."""
    def __init__(self, m, sil, S):
        self.m, self.sil, self.S = m, sil, S
        self.fb_c, self.fb_left, self.prev, self.quiet, self.moments = NONE, 0, QUIET, 0, 0
        self.parallel = hasattr(m, "_chunk") and all(r == 1 for r in getattr(m, "rates", [1])) and not getattr(m, "motor_n", 0)
        self.hs = [torch.zeros(1, m.C, m.G, m.G, m.G) for _ in range(m.L)] if self.parallel else None
        self.live_fn, self.live_hs = None, None
        self.fb_buf = torch.empty(1, dtype=torch.long)
        self.state = m.zero_state(1, sil[None])
        self.logits = m.speak_logits(self.state[0]) if not hasattr(m, "_chunk") else None

        # StreamPipe already provides a fused, inference-only single-moment path.
        # Tracing/fusing it once avoids Python dispatch and dozens of tiny tensor
        # operations on every generated moment. Fall back transparently if a
        # particular PyTorch/model combination cannot trace it.
        if self.parallel and hasattr(m, "make_live") and os.environ.get("CHAT_LIVE_COMPILE", "1") != "0":
            try:
                self.live_fn, self.live_hs = m.make_live(1)
            except Exception as e:
                print(f"[live compile unavailable; using regular step: {e}]", flush=True)

    def noise(self, n): return self.sil.expand(n, -1) + 0.3 * torch.randn(n, self.sil.shape[-1])

    def decide(self):                                    # what is it saying right now? returns a letter when a new one starts
        c = int(self.logits.argmax(1)); letter = None
        if c != QUIET and c != self.prev: letter = chr(c); self.fb_c, self.fb_left, self.quiet = c, self.S, 0
        elif c == QUIET: self.quiet += 1
        self.prev = c; return letter

    def tick(self, frame):                               # one moment: hear `frame`, hear its own last letter, decide
        self.fb_buf.fill_(self.fb_c if self.fb_left > 0 else NONE)
        fb = self.fb_buf
        self.fb_left -= 1
        if self.live_fn is not None:
            self.live_hs, self.logits = self.live_fn(self.live_hs, frame[None], fb)
        else:
            self.state = self.m.step(self.state[0], self.state[1], frame[None], fb)
            self.logits = self.m.speak_logits(self.state[0])
        self.moments += 1
        return self.decide()

    def listen(self, frames):                            # a whole known stretch of sound (nobody is speaking back): one parallel pass for pipes, else moment by moment
        if self.parallel:
            hs = list(self.live_hs.unbind(0)) if self.live_hs is not None else self.hs
            top, _, *new_hs = self.m._chunk(frames[None], torch.full((1, len(frames)), NONE, dtype=torch.long), *hs)
            if self.live_hs is not None:
                self.live_hs = torch.stack(new_hs)
            else:
                self.hs = new_hs
            self.logits = self.m.mouth(top[:, -1]); self.moments += len(frames)
        else:
            for f in frames: self.state = self.m.step(self.state[0], self.state[1], f[None], torch.full((1,), NONE)); self.moments += 1
            self.logits = self.m.speak_logits(self.state[0])



def _nice(out):
    """arithmetic answers are spoken as working (the problem, then value / steps left ...): show the answer (the LAST word) after it"""
    w = out.split()
    if len(w) >= 4 and (w[1] in ("plus", "minus") or w[0] == "double") and all(x.isalpha() for x in w): return f"{out}    => {w[-1]}"
    return out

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
        torch.set_num_threads(1); self.moment_s = 0.01 * self.stride
        if alwayson: threading.Thread(target=self._idle, daemon=True).start()

    def _idle(self):                                                           # the brain keeps running: room noise in, spontaneous firing, speech out if it wants
        nxt = time.time(); r = self.r
        with torch.inference_mode():
            while not self.stop.is_set():
                if self.waiting: time.sleep(0.002); nxt = time.time(); continue
                with self.lock:
                    q = r.quiet; letter = r.tick(r.noise(1)[0])
                if letter and self.on_letter: self.on_letter(letter, q > 150)
                nxt += self.moment_s; d = nxt - time.time()
                if d > 0: time.sleep(d)
                else:
                    time.sleep(0)
                    if d < -1.0: nxt = time.time()

    def status(self):
        up = time.time() - self.t_start; r = self.r
        return f"{'always-on' if self.alwayson else 'on-demand'} | up {up:.0f}s | {r.moments} moments run ({r.moments / max(up, 1e-9):.0f}/s; real time = {1 / self.moment_s:.0f}/s) | spontaneous firing {self.spont}"

    def ask(self, line):
        r = self.r; self.waiting += 1
        try: self.lock.acquire()
        finally: self.waiting -= 1                                  # (also if Ctrl+C arrives while waiting for the brain)
        try:
            with torch.inference_mode():
                T0 = time.time(); torch.set_num_threads(NT); mel = self.pool(self.voice.mel(line, self.st)); T1 = time.time()
                r.listen(torch.cat([r.noise(max(2, GAP // self.stride)), mel, r.noise(6)])); T2 = time.time()
                torch.set_num_threads(1); out, started, steps = "", False, 0; letter = r.decide()
                # Generate the random room-noise block once. Repeated randn/expand
                # allocations inside the character loop are avoidable overhead.
                reply_noise = r.noise(701)
                while True:
                    if letter: out += letter; started = True
                    if (started and r.quiet > STOP // self.stride) or (not started and steps > (self.LAT + 60) // self.stride) or steps > 700: break
                    letter = r.tick(reply_noise[steps]); steps += 1
                T3 = time.time()
                if AFTER > 0: torch.set_num_threads(NT); r.listen(r.noise(AFTER // self.stride)); torch.set_num_threads(1)
        finally: self.lock.release()
        return out, f"voice {T1-T0:.2f}s | question {len(mel)} moments in {T2-T1:.2f}s | reply {steps} moments in {T3-T2:.2f}s | total {T3-T0:.2f}s"

    def close(self):
        self.stop.set()
        try: self.voice.p.terminate()
        except Exception: pass


def run_cli(chat):
    chat.on_letter = lambda l, nl: (sys.stdout.write(("\nctm (unprompted)> " if nl else "") + l), sys.stdout.flush())
    print("ALWAYS-ON: the brain keeps running between your questions." if chat.alwayson else "on-demand: the brain only computes while it answers (add --alwayson to keep it running constantly).", "Type a question; ':status' shows its uptime; empty line quits.", flush=True)
    if chat.feedback: print("FEEDBACK is on: each reply is fed back to it as the next prompt (" + (f"{chat.feedback} rounds" if chat.feedback > 0 else "no limit, Ctrl+C stops the chain") + ").", flush=True)
    while True:
        try: line = input("you> ").strip()
        except (EOFError, KeyboardInterrupt): break
        if not line: break
        if line == ":status": print("     " + chat.status()); continue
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
    box.pack(side="bottom", fill="x"); status.pack(side="bottom", fill="x"); sb.pack(side="right", fill="y"); log.pack(side="left", fill="both", expand=True)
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

    def send(_=None):
        line = entry.get().strip(); entry.delete(0, "end")
        if not line: return
        ui.put(("you", line))
        if line == ":status": ui.put(("sys", chat.status()))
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
    a = sys.argv; spont = float(a[a.index("--spont") + 1]) if "--spont" in a else None
    print("loading the model and the voice ...", flush=True)
    chat = Chat(a[1], spont, "--alwayson" in a); chat.feedback = feedback_rounds(a)
    if "--selftest" in a: return run_gui(chat, a[a.index("--selftest") + 1])
    if "--cli" in a or not sys.stdin.isatty(): return run_cli(chat)
    run_gui(chat)


if __name__ == "__main__":
    main()
