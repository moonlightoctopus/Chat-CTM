"""Mid-sized scripted chat set (~450 exchanges, lowercase, short replies) - a stepping stone to real dialogue."""
import random

NUM = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
       "seventeen eighteen nineteen twenty twenty-one twenty-two twenty-three twenty-four twenty-five").split()
NUM = [n.replace("-", " ") for n in NUM]
CAPITALS = dict(france="paris", italy="rome", spain="madrid", japan="tokyo", egypt="cairo", germany="berlin", china="beijing",
                canada="ottawa", russia="moscow", greece="athens", norway="oslo", peru="lima", cuba="havana", kenya="nairobi",
                india="delhi", ireland="dublin", portugal="lisbon", austria="vienna", sweden="stockholm", poland="warsaw")
SOUNDS = dict(cow="moo", dog="woof", cat="meow", duck="quack", sheep="baa", pig="oink", horse="neigh", owl="hoot", lion="roar", bee="buzz")
COLORS = {"the sky": "blue", "grass": "green", "snow": "white", "a banana": "yellow", "coal": "black", "a tomato": "red",
          "an orange": "orange", "the sun": "yellow", "a plum": "purple", "chocolate": "brown"}
OPP = dict(hot="cold", up="down", big="small", fast="slow", day="night", happy="sad", open="closed", full="empty", old="young", hard="soft")
DAYS = "monday tuesday wednesday thursday friday saturday sunday".split()
WORDS = ("cat dog apple banana river mountain window garden pencil rabbit orange cloud bridge candle forest "
         "ocean button yellow silver thunder pillow ladder basket monkey pepper rocket violin whisper").split()
NAMES = "anna ben carl dana emma finn gina hugo iris jack".split()
GREET = [("hello", "hello"), ("hi there", "hi"), ("hey", "hey there"), ("good morning", "good morning"), ("good night", "sleep well"),
         ("good evening", "good evening"), ("how are you", "i am fine"), ("what is your name", "i am ctm"),
         ("thank you", "you are welcome"), ("goodbye", "see you soon"), ("who are you", "i am a continuous three d model"),
         ("are you a person", "no i am a network")]
YESNO = [("is the sky blue", "yes"), ("is snow hot", "no"), ("is fire hot", "yes"), ("is ice warm", "no"), ("can birds fly", "yes"),
         ("can fish walk", "no"), ("is the sun a star", "yes"), ("is water dry", "no")]


def synth_pairs(seed=0):
    p = []
    for a in range(0, 11):
        for b in range(0, 11):
            p.append((f"what is {NUM[a]} plus {NUM[b]}", NUM[a + b]))
    for a in range(0, 11):
        for b in range(0, a + 1):
            if (a + b) % 3 == 0: p.append((f"what is {NUM[a]} minus {NUM[b]}", NUM[a - b]))
    for a in range(0, 6):
        for b in range(0, 6):
            if (a * b) % 2 == 0 or a == b: p.append((f"what is {NUM[a]} times {NUM[b]}", NUM[a * b]))
    for n in range(2, 8): p.append((f"count to {NUM[n]}", " ".join(NUM[1:n + 1])))
    for c, k in CAPITALS.items(): p.append((f"what is the capital of {c}", k))
    for a, s in SOUNDS.items(): p.append((f"what does a {a} say", s))
    for o, c in COLORS.items(): p.append((f"what color is {o}", c))
    for o, c in OPP.items(): p.append((f"what is the opposite of {o}", c))
    for i, d in enumerate(DAYS): p.append((f"what comes after {d}", DAYS[(i + 1) % 7]))
    for w in WORDS: p.append((f"say {w}", w))
    for n in NAMES: p.append((f"my name is {n}", f"nice to meet you {n}"))
    p += GREET + YESNO
    random.Random(seed).shuffle(p)
    return p
