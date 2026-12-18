"""The LLM half of the genetic algorithm: runs on the PC, CPU only (never touches the integrated GPU), and keeps writing validated MUTANT RECIPES into
<relay>/data/evolve_pool/ for the laptop's evolve.py to pick up.   python evolve_llm.py [--model qwen3:8b] [--max_pending 8]
It reads the current parent recipe (<relay>/data/evolve_parent.py) and the results so far (<relay>/results/evolve/log.jsonl), asks the model for ONE changed copy of the
recipe on a rotating theme, checks it (safe imports only, right hook shapes - evolve.check_recipe) and drops it in the pool.  Start Ollama first (CPU only):
   OLLAMA_LLM_LIBRARY=cpu CUDA_VISIBLE_DEVICES=-1 ollama serve"""
import argparse, hashlib, json, os, re, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import evolve

CONTRACT = """You are improving how a small speech-to-text-reply neural network is TRAINED.  The training recipe is one python file.  It may contain:

PARAMS = dict(first_w=..., reply_quiet=..., aux_w=..., kind_w=..., ctc_w=..., surprise_w=..., fb_noise=..., spont=..., lr=..., quiet_w=..., ema=..., aux_span='full' or 'pre', splice_p=...)
   numeric settings (first_w: extra loss weight on the first two letters of a reply; reply_quiet: weight of the 'quiet' targets INSIDE a reply, the stop-here/continue decisions;
   aux_w / kind_w: weight of the answer / question-kind classifier losses; ctc_w: hearing loss; surprise_w: learn harder from exchanges it got wrong; fb_noise: chance that the letter
   it hears itself say is a random wrong one; spont: spontaneous firing level; lr: base learning rate; quiet_w: loss weight of quiet targets in general; ema: weight smoothing;
   splice_p: share of training questions built by splicing recorded words; rl_w (0 to 2, default 0): weight of REWARD-DRIVEN trial and error: the network free-runs on its own sampled
   words, gets one reward per reply (how close it was, +1 if exact) and is nudged toward what beat its average - brain-like, but each update costs several seconds, so it trades against supervised steps).
def lr_mult(frac):  -> float multiplier on the learning rate, frac = training progress from 0 to 1.
def token_weights(TG, wins, S, LATENCY, QUIET): -> float tensor of the same shape as TG (B,T): extra loss weight per target moment.  TG holds the target class per moment (letters 0-255,
   QUIET=256 means stay quiet, -100 = ignore).  wins[b] = list of (p0, pend, rend, reply, say): moment where the question starts, where it ends, where the reply window ends, the reply text,
   the question text.  The reply is spoken from moment pend+LATENCY, one letter every S moments (a letter, then S-1 quiet moments).
def augment(M, FB, TG, wins): -> (M, FB), same shapes.  M (B,T,F) float sound frames (normalised), FB (B,T) long = the letter it hears itself say (257 = nothing).
Rules: python only; imports allowed: torch, math, random; no file, os, sys or eval access; every hook optional; values must stay finite; keep it short and correct.
The goal: after a few minutes of training the network should SAY the correct reply to questions worded in ways it has not heard.  Known: weighting the quiet moments inside a reply
(reply_quiet) raised exact answers from 0.117 to 0.188; a higher learning rate, first_w 6 and more wordings alone did not help; the common failure is stopping too early or running on
(four -> fourteen, nineteen -> nine), and wrong first letters.

EXAMPLE of a correct token_weights hook (note: wins[b] is a LIST of exchanges, each a 5-tuple):
def token_weights(TG, wins, S, LATENCY, QUIET):
    w = torch.ones(TG.shape)
    for b, ws in enumerate(wins):
        for (p0, pend, rend, reply, say) in ws:
            s0 = pend + LATENCY; e0 = min(s0 + len(reply) * S, TG.shape[1])
            w[b, s0:min(s0 + 2 * S, TG.shape[1])] *= 2.0          # first two letters
            w[b, max(e0 - 2 * S, 0):min(e0 + 4, TG.shape[1])] *= 2.0   # the last letter and the quiet moments after it
    return w
EXAMPLE of an augment hook:
def augment(M, FB, TG, wins):
    g = 1.0 + 0.05 * (torch.rand(M.shape[0], 1, 1) * 2 - 1)
    return M * g + 0.02 * torch.randn(M.shape), FB"""

THEMES = ["change the per-token loss weights (token_weights): e.g. weight the first letters, the last letter, the quiet moments right after the last letter, long or short replies differently",
          "add or change data augmentation (augment): e.g. gain, noise, masking of frames, dropping the echo letters FB sometimes, mixing speeds",
          "change the learning-rate schedule (lr_mult) and the numeric PARAMS together",
          "make two small changes of your own choice that you believe will make the network say exactly the right reply more often",
          "make the network rely less on hearing its own previous letter (FB) and more on remembering the question"]


def ask(model, parent, history, theme, temperature, bad_code=None, error=None):
    hist = "\n".join(f"- {h.get('desc', '')[:110]} -> fit {h.get('fit', 0):.3f}" for h in history[-12:]) or "(no results yet)"
    msg = (f"{CONTRACT}\n\nCURRENT BEST RECIPE:\n```python\n{parent}\n```\nRESULTS SO FAR (higher fit is better; fit = exact + 0.25*letter match; noise is about +-0.04):\n{hist}\n\n"
           f"TASK: write ONE modified copy of the recipe. Theme: {theme}.\nReturn the COMPLETE new recipe file in a single ```python block and nothing else.")
    if bad_code: msg += "\n\nYOUR PREVIOUS ATTEMPT FAILED:\n```python\n" + bad_code + "\n```\nERROR: " + str(error) + "\nFix it and return the complete corrected recipe in one ```python block."
    body = json.dumps(dict(model=model, messages=[{"role": "user", "content": msg}], stream=False, think=False,
                           options=dict(num_gpu=0, temperature=temperature, num_predict=1800, num_ctx=6144, top_p=0.95))).encode()
    req = urllib.request.Request("http://localhost:11434/api/chat", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r: out = json.loads(r.read())["message"]["content"]
    m = re.search(r"```(?:python)?\n(.*?)```", out, re.S)
    return (m.group(1) if m else out).strip() + "\n"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--model", default="qwen3:8b"); ap.add_argument("--max_pending", type=int, default=8); ap.add_argument("--once", action="store_true"); a = ap.parse_args()
    relay = evolve.find_relay(); pool = os.path.join(relay, "data", "evolve_pool"); os.makedirs(pool, exist_ok=True); tmp = os.path.join(HERE, "evo_llm_tmp"); os.makedirs(tmp, exist_ok=True)
    n = 0; seen = set()
    while True:
        pending = [f for f in os.listdir(pool) if f.endswith(".py")]
        if len(pending) >= a.max_pending: time.sleep(120); continue
        pf = os.path.join(relay, "data", "evolve_parent.py"); parent = open(pf, encoding="utf8").read() if os.path.isfile(pf) else evolve.SEED
        lf = os.path.join(relay, "results", "evolve", "log.jsonl"); hist = [json.loads(l) for l in open(lf, encoding="utf8")] if os.path.isfile(lf) else []
        theme = THEMES[n % len(THEMES)]; n += 1; t0 = time.time()
        try: src = ask(a.model, parent, hist, theme, temperature=0.7 + 0.1 * (n % 4))
        except Exception as e: print("llm error:", e, flush=True); time.sleep(60); continue
        h = hashlib.md5(src.encode()).hexdigest()[:8]; p = os.path.join(tmp, f"llm_{int(time.time())}_{h}.py")
        if h in seen or src.strip() == parent.strip() or "PARAMS" not in src: print(f"[{time.strftime('%H:%M')}] rejected (duplicate / no PARAMS), theme: {theme[:40]}", flush=True); continue
        open(p, "w", encoding="utf8").write(src); seen.add(h); ok, msg = evolve.check_recipe(p)
        print(f"[{time.strftime('%H:%M')}] {time.time() - t0:.0f}s theme '{theme[:50]}' -> {'VALID' if ok else 'invalid: ' + msg[-120:].replace(chr(10), ' ')}", flush=True)
        if not ok:                                                                   # one repair attempt with the error message
            try: src2 = ask(a.model, parent, hist, theme, temperature=0.5, bad_code=src, error=msg[-300:])
            except Exception as e: print("llm error:", e, flush=True); continue
            open(p, "w", encoding="utf8").write(src2); ok, msg = evolve.check_recipe(p); print(f"[{time.strftime('%H:%M')}]   repair -> {'VALID' if ok else 'still invalid: ' + msg[-100:].replace(chr(10), ' ')}", flush=True)
        if ok: os.replace(p, os.path.join(pool, os.path.basename(p)))
        if a.once: break


if __name__ == "__main__":
    main()
