"""Run the always-on model LIVE.  It runs continuously, 100 moments a second, whether or not you say anything.
Type a line and press Enter: it is spoken (Piper voice) into its ear as sound, in the middle of the running stream.
Whatever it says is printed the moment it says it.  Ctrl+C stops it.

  python live.py pilot/st1.pt [--spont 0.05] [--fast]       (--fast: do not wait for real time)"""
import sys, threading, queue, time, torch
import online
from stream import build, QUIET, S
from ca import NONE


def main():
    ck_path = sys.argv[1]; fast = "--fast" in sys.argv
    ck = torch.load(ck_path, map_location="cpu"); cfg = ck["cfg"]; st = ck["stats"]
    spont = float(sys.argv[sys.argv.index("--spont") + 1]) if "--spont" in sys.argv else cfg.get("spont", 0.0)
    cfg = dict(cfg, spont=spont); m = build(cfg); m.load_state_dict(ck["model"]); m.eval(); m.begin()
    sil = ((st["floor"] - st["mean"]) / st["std"]); m.silence.copy_(sil)
    torch.set_num_threads(4)
    frames = queue.Queue()

    def ears():                                                         # typed lines become sound in its ear
        for line in sys.stdin:
            line = line.strip()
            if not line: continue
            mel = online.hear(line, st, "piper", "x", 0)[0]
            for f in mel: frames.put(f)

    threading.Thread(target=ears, daemon=True).start()
    print(f"running (spontaneous firing {spont}).  Type to talk to it; it answers when it wants to.", flush=True)
    x, h = m.zero_state(1, sil[None])
    fb_c, fb_left, t, quiet_for, prev = NONE, 0, 0, 0, QUIET
    with torch.no_grad():
        while True:
            t0 = time.time()
            try: f = frames.get_nowait()
            except queue.Empty: f = sil + 0.3 * torch.randn_like(sil)           # room noise when nobody speaks
            fb = torch.full((1,), fb_c if fb_left > 0 else NONE); fb_left -= 1
            x, h = m.step(x, h, f[None], fb)
            c = int(m.speak_logits(x).argmax(1))
            if c != QUIET and c != prev:                                   # a letter starts -> say it once
                if quiet_for > 150: sys.stdout.write("\nctm> ")
                sys.stdout.write(chr(c)); sys.stdout.flush(); fb_c, fb_left, quiet_for = c, S, 0
            elif c == QUIET: quiet_for += 1
            prev = c
            t += 1
            if not fast: time.sleep(max(0.0, 0.01 - (time.time() - t0)))


if __name__ == "__main__":
    main()
