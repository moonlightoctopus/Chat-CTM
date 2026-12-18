"""A 16x16 picture to go with some prompts during practice (a training aid, like seeing while hearing).  Numbers are shown as that many dots -
quantities, not symbols - so 'two plus three' comes with 2 dots on the left and 3 on the right.  The grid is streamed one row per moment
(16 values at a time, y = time), so it is a continuous input like the sound.  At chat time the grid is blank."""
import re, torch
from chat_synth2 import NUM

WORD2N = {w.replace("-", " "): i for i, w in enumerate(NUM)}
_SPOTS = [(r, c) for r in range(1, 15, 2) for c in range(1, 8, 2)] + [(r, c) for r in range(2, 15, 2) for c in range(2, 8, 2)]   # fixed dot places in a half


def numbers(text):
    t = " " + re.sub(r"[^a-z ]", " ", text.lower()) + " "
    found = []
    for w in sorted(WORD2N, key=len, reverse=True):                 # 'twenty one' before 'one'
        for m in re.finditer(r"(?<= )" + w + r"(?= )", t):
            if not any(a <= m.start() < b for a, b, _ in found): found.append((m.start(), m.end(), WORD2N[w]))
    return [n for _, _, n in sorted(found)]


def grid_for(text):
    ns = numbers(text)
    if not ns or len(ns) > 2 or max(ns) > len(_SPOTS): return None
    g = torch.zeros(16, 16)
    for half, n in enumerate(ns if len(ns) == 2 else ns + []):
        for (r, c) in _SPOTS[:n]: g[r, c + 8 * half] = 1.0
    if len(ns) == 1: g[:, 8:] = g[:, :8].flip(1) * 0                   # one number: left half only
    return g


def batch(texts, p=1.0):
    gs = [grid_for(t) if torch.rand(1).item() < p else None for t in texts]
    return torch.stack([g if g is not None else torch.zeros(16, 16) for g in gs])


if __name__ == "__main__":
    for t in ["what is two plus three", "what comes after nine", "is six odd or even", "which is bigger twelve or twenty one", "hi"]:
        g = grid_for(t); print(t, numbers(t), None if g is None else int(g.sum()))
    print("\n".join("".join("#" if x else "." for x in row) for row in grid_for("what is two plus three").int().tolist()))


import hashlib
def word_code(w):
    """fixed 16-bit code for a word (from a hash of its letters): the same word always gives the same 16 on/off values"""
    h = int(hashlib.md5(w.encode("latin1", "replace")).hexdigest()[:4], 16)
    return torch.tensor([(h >> b) & 1 for b in range(16)], dtype=torch.float32)


def codes_for(inner, p=1.0):
    """inner (B,Li) byte tensor (-100 pad) -> (B,Li,16): each letter position carries the code of the word it belongs to (spaces/marks: zeros).
    A sample gets codes with probability p (otherwise all zeros), so the network also learns to do without them, as when talking."""
    B, Li = inner.shape; out = torch.zeros(B, Li, 16)
    for b in range(B):
        if torch.rand(1).item() >= p: continue
        row = inner[b].tolist(); i = 0
        while i < Li:
            if 97 <= row[i] <= 122 or row[i] == 39:
                j = i
                while j < Li and (97 <= row[j] <= 122 or row[j] == 39): j += 1
                out[b, i:j] = word_code(bytes(row[i:j]).decode("latin1"))
                i = j
            else: i += 1
    return out
