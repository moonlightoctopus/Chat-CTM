"""Scripted chat sanity check with the Piper voice: python chat_check.py <ckpt> [--backend sapi]   (what a user would type; the model hears it spoken)"""
import sys, torch, online
backend = "sapi" if "--backend" in sys.argv and sys.argv[sys.argv.index("--backend") + 1] == "sapi" else "piper"
m, st = online.load(sys.argv[1], "data_toy.pt")
for q in ["Hi!", "How are you?", "What is your name?", "What is two plus three?", "What comes after nine?", "Which is bigger, four or seven?", "Is six odd or even?", "Spell cat.", "Say hello.", "Good night."]:
    mel = online.hear(q, st, backend, "x", 0)
    r = online.reply(m, mel)
    print(f"you> {q}\nctm> {r}   [heard: {getattr(m, 'last_heard', '')!r}]", flush=True)
