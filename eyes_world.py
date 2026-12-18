"""Eyes: a tiny SEEN world.  A scene is a 16x16 RGB raster with 1-3 coloured shapes on a 3x3 layout; questions about it are asked in speech and answered in a word.
Same lesson as chat_synth16: an answer must be a FIXED function of (scene, question), never random.

  scene = dict(img=float32 (16,16,3) in 0..1, shapes=[dict(shape, color, row, col)])      row 0 = top, col 0 = left
  make_scene(rng) -> scene          rasterize(shapes) -> img
  questions(scene, rng) -> [(kind, question text, answer text)]        (several wordings per intent; answers are single words)
  python eyes_world.py            prints a few scenes as ASCII with their questions
"""
import random
import numpy as np

COLORS = {"red": (1.0, 0.1, 0.1), "green": (0.1, 0.9, 0.1), "blue": (0.15, 0.3, 1.0), "yellow": (1.0, 0.9, 0.1)}
SHAPES = ["circle", "square", "triangle"]
COLS, ROWS = ["left", "middle", "right"], ["top", "middle", "bottom"]
NUM = ["zero", "one", "two", "three"]
N = 16; CELL = 5                                                            # 3 x 3 cells of 5x5 pixels (+1 px margin)


def _stamp(shape):
    """5x5 boolean mask of a shape"""
    m = np.zeros((CELL, CELL), bool); c = (CELL - 1) / 2
    for y in range(CELL):
        for x in range(CELL):
            if shape == "square": m[y, x] = True
            elif shape == "circle": m[y, x] = (y - c) ** 2 + (x - c) ** 2 <= (c + 0.4) ** 2 and not (y in (0, CELL - 1) and x in (0, CELL - 1))
            elif shape == "triangle": m[y, x] = abs(x - c) <= (y / (CELL - 1)) * c + 0.01
    return m


def rasterize(shapes):
    img = np.zeros((N, N, 3), np.float32)
    for s in shapes:
        y0, x0 = 1 + s["row"] * CELL, 1 + s["col"] * CELL; mask = _stamp(s["shape"]); col = np.array(COLORS[s["color"]], np.float32)
        img[y0:y0 + CELL, x0:x0 + CELL][mask] = col
    return img


def make_scene(rng):
    n = rng.choice([1, 2, 2, 3, 3]); cells = rng.sample([(r, c) for r in range(3) for c in range(3)], n); cols = rng.sample(list(COLORS), n)   # colours are unique in a scene
    shapes = [dict(shape=rng.choice(SHAPES), color=cols[i], row=cells[i][0], col=cells[i][1]) for i in range(n)]
    return dict(img=rasterize(shapes), shapes=shapes)


def _pos(s):   # one word for where a shape is
    return COLS[s["col"]] if s["col"] != 1 else ROWS[s["row"]] if s["row"] != 1 else "middle"


def questions(scene, rng):
    S = scene["shapes"]; out = []; pick = rng.choice
    for s in S:                                                              # by colour: unambiguous
        out.append(("shape_of", pick(["What shape is the {c} one?", "Which shape is {c}?", "What is the shape of the {c} one?"]).format(c=s["color"]), s["shape"]))
        out.append(("where", pick(["Where is the {c} one?", "Where is the {c} shape?", "Which side is the {c} one on?"]).format(c=s["color"]), _pos(s)))
    for sh in SHAPES:                                                        # by shape, when exactly one of that shape
        m = [s for s in S if s["shape"] == sh]
        if len(m) == 1: out.append(("color_of", pick(["What color is the {s}?", "Which color is the {s}?", "What is the color of the {s}?"]).format(s=sh), m[0]["color"]))
    out.append(("count", pick(["How many shapes are there?", "How many shapes can you see?", "Count the shapes."]), NUM[len(S)]))
    c = pick(list(COLORS)); out.append(("has_color", pick(["Is there a {c} shape?", "Can you see {c}?", "Is anything {c}?"]).format(c=c), "yes" if any(s["color"] == c for s in S) else "no"))
    sh = pick(SHAPES); out.append(("has_shape", pick(["Is there a {s}?", "Can you see a {s}?"]).format(s=sh), "yes" if any(s["shape"] == sh for s in S) else "no"))
    return out


def ascii_scene(scene):
    code = {"red": "R", "green": "G", "blue": "B", "yellow": "Y"}; img = scene["img"]; rows = []
    for y in range(N):
        row = ""
        for x in range(N):
            px = img[y, x]
            row += "." if px.max() < 0.05 else code[min(COLORS, key=lambda k: sum((px[i] - COLORS[k][i]) ** 2 for i in range(3)))]
        rows.append(row)
    return "\n".join(rows)


if __name__ == "__main__":
    rng = random.Random(3); from collections import Counter; allq = Counter()
    for i in range(3):
        sc = make_scene(rng); print(ascii_scene(sc)); print([f"{s['color']} {s['shape']} @ {_pos(s)}" for s in sc["shapes"]])
        for k, q, a in questions(sc, rng): print(f"   [{k}] {q} -> {a}")
        print()
    for _ in range(2000):
        for k, q, a in questions(make_scene(rng), rng): allq[(k, a)] += 1
    print("answer balance (kind, answer) examples:", sorted(allq.items(), key=lambda x: -x[1])[:10], "...", len(allq), "kind/answer combos")


# ---------------------------------------------------------------- question BANK: every question text that can be asked, with its meaning, and a train / unseen WORDING split
TEMPLATES = {   # kind: (arg kind, [train wordings], [unseen wordings])
    "shape_of": ("color", ["What shape is the {a} one?", "Which shape is {a}?", "Tell me the shape of the {a} one.", "The {a} one, what shape is it?"], ["What is the shape of the {a} one?", "Can you tell me which shape is {a}?"]),
    "where": ("color", ["Where is the {a} one?", "Where is the {a} shape?", "Tell me where the {a} one is.", "Where can I find the {a} one?"], ["Which side is the {a} one on?", "Where is the {a} one located?"]),
    "color_of": ("shape", ["What color is the {a}?", "Which color is the {a}?", "Tell me the color of the {a}.", "The {a}, what color is it?"], ["What is the color of the {a}?", "Can you tell me what color the {a} is?"]),
    "count": (None, ["How many shapes are there?", "Count the shapes.", "How many things are there?", "Tell me how many shapes there are."], ["How many shapes can you see?", "What is the number of shapes?"]),
    "has_color": ("color", ["Is there a {a} shape?", "Is anything {a}?", "Do you see a {a} shape?", "Is there something {a}?"], ["Can you see {a}?", "Is any shape {a}?"]),
    "has_shape": ("shape", ["Is there a {a}?", "Do you see a {a}?", "Is a {a} here?"], ["Can you see a {a}?", "Is there any {a}?"]),
}
LEAD_TRAIN = ["Hey, ", "Please, ", "Quick question, "]; LEAD_UNSEEN = ["Tell me, ", "Excuse me, ", "I wonder, "]


def bank():
    """[dict(text, kind, arg, split)]  -  the audio for these is rendered once; the SCENE is drawn fresh each time it is asked.  Train wordings also come with lead-ins; unseen wordings use other templates AND other lead-ins."""
    out = []; n = 0
    for kind, (argk, tr, un) in TEMPLATES.items():
        args = list(COLORS) if argk == "color" else SHAPES if argk == "shape" else [None]
        for split, temps, leads in (("train", tr, LEAD_TRAIN), ("unseen", un, LEAD_UNSEEN)):
            for t in temps:
                for a in args:
                    txt = t.format(a=a) if a else t; out.append(dict(text=txt, kind=kind, arg=a, split=split))
                    ld = leads[n % len(leads)]; n += 1; out.append(dict(text=ld + txt[0].lower() + txt[1:], kind=kind, arg=a, split=split))
    return out


def answer(scene, kind, arg):
    """the fixed answer, or None when the question has no single answer in this scene (e.g. 'the circle' when there are two)"""
    S = scene["shapes"]
    if kind == "shape_of": m = [s for s in S if s["color"] == arg]; return m[0]["shape"] if m else None
    if kind == "where": m = [s for s in S if s["color"] == arg]; return _pos(m[0]) if m else None
    if kind == "color_of": m = [s for s in S if s["shape"] == arg]; return m[0]["color"] if len(m) == 1 else None
    if kind == "count": return NUM[len(S)]
    if kind == "has_color": return "yes" if any(s["color"] == arg for s in S) else "no"
    if kind == "has_shape": return "yes" if any(s["shape"] == arg for s in S) else "no"
