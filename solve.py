"""SOLVE a known stretch of sound in one pass, then hand over to step() for the reply (chat_fast --use_solve).

The grid is a circuit whose valves depend on the sound, so it cannot be solved once for all inputs.  But a question is known in full before
the reply starts, and each layer's valves are set only by the layer below, so its whole time line has an exact solution (the parallel scan,
StreamPipe._chunk).  The hearing and speech areas are recurrent networks run over the whole stretch in one call.  Only the listening memory
is still walked moment by moment (it writes its store as it goes).  Same equations as step(); the reply is stepped as before, because each
letter feeds back into it."""
import torch

from ca import NONE


def usable(m):
    return hasattr(m, "_chunk") and m.motor_n and all(r == 1 for r in m.rates) and getattr(m, "td_in", None) is None


def listen(m, state, frames):
    """state = what m.step() carries, frames (T, F) with nobody speaking -> the same state after T moments"""
    hs, _, t = state[0], state[1], state[2]
    mh, _, ls, ha = tuple(state[3]) + (None,) * (4 - len(state[3]))      # a fresh state has only (mh, sp)
    mel = frames[None]
    fb = torch.full((1, len(frames)), NONE, dtype=torch.long, device=frames.device)
    top, heard, *new = m._chunk(mel, fb, *hs)
    sound = mel[..., :40]
    hl = m.hear_head(heard)
    area = m.hear_area
    if area is not None:                                   # HearArea.step() for all moments at once, continuing from its state
        past, h = ha if ha is not None else (sound.new_zeros(1, 4, 40), None)
        win = torch.cat([past, sound - m.silence], 1).float()
        s = torch.tanh(area.snd(win.transpose(1, 2))).transpose(1, 2)
        g, h = area.gru(torch.cat([torch.tanh(area.pin(heard.float())), s], -1), h)
        hl = hl + area.out(g).to(hl.dtype)
        ha = (win[:, -4:], h)
    sp, mh = m._speech(top, fb, mh, hl)
    if m.listen is not None:
        g_speech = m._g
        probs = hl.float().softmax(-1)[..., :256]
        for i in range(len(frames)):
            add, ls = m.listen.step(sound[:, i], m.silence, fb[:, i], heard[:, i].float(), probs[:, i], g_speech[:, i], ls)
        sp = torch.cat([sp[:, :-1], sp[:, -1:] + add[:, None].to(sp.dtype)], 1)       # only the last moment's letter is read
    return (list(new), top[:, -1], t + len(frames), (mh, sp[:, -1], ls, ha)), None


def check(path, moments=(150, 100), seed=0):
    """compare the one-pass solution with step-by-step on a loaded model and report time and agreement"""
    import time
    from stream import build
    ck = torch.load(path, map_location="cpu")
    m = build(dict(ck["cfg"], spont=0.0))
    m.load_state_dict(ck["model"])
    m.eval()
    m.begin()
    st = ck["stats"]
    sil = (st["floor"] - st["mean"]) / st["std"]
    m.silence.copy_(sil)
    if not usable(m):
        print("this model has no one-pass solution; --use_solve leaves it stepping")
        return
    torch.manual_seed(seed)
    a = b = m.zero_state(1, sil[None])
    with torch.no_grad():
        for n in moments:                                   # two stretches: the second starts from a carried-over state
            frames = sil.expand(n, -1) + 0.3 * torch.randn(n, sil.shape[-1])
            frames[20:n - 20] += 2.0 * torch.rand(n - 40, sil.shape[-1])
            torch.set_num_threads(4)
            t0 = time.time()
            for f in frames:
                a = m.step(a[0], a[1], f[None], torch.full((1,), NONE))
            t1 = time.time()
            b = listen(m, b[0], frames)
            t2 = time.time()
            la, lb = m.speak_logits(a[0]), m.speak_logits(b[0])
            print(f"{n} moments: step by step {t1 - t0:.2f}s, solved {t2 - t1:.2f}s (x{(t1 - t0) / (t2 - t1):.1f}); "
                  f"largest letter-score difference {(la - lb).abs().max():.4f}, same letter: {bool(la.argmax() == lb.argmax())}")
