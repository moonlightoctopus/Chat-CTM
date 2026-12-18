"""Chat set v2: natural casing + punctuation, multi-word replies, paraphrased prompts (~350 exchanges).
Prompts are spoken as written (punctuation gives the TTS question/statement prosody); replies are the exact text the
model must produce, capitals and punctuation included."""
import random

NUM = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
       "eighteen nineteen twenty twenty-one twenty-two twenty-three twenty-four twenty-five").split()
cap = lambda s: s[:1].upper() + s[1:]

GREET = [("Hi!", "Hello!"), ("Hello!", "Hi there!"), ("Hey!", "Hey! Nice to hear you."), ("Hi there!", "Hello! How can I help?"),
         ("Hello there.", "Hello to you too!"), ("Good morning!", "Good morning! I hope you slept well."),
         ("Good afternoon!", "Good afternoon!"), ("Good evening!", "Good evening to you!"), ("Good night.", "Good night! Sleep well."),
         ("Goodbye!", "Goodbye! See you soon."), ("See you later.", "See you later!"), ("Bye!", "Bye for now!"),
         ("Thank you.", "You are welcome!"), ("Thanks!", "No problem!"), ("Thanks a lot.", "Anytime!")]
STATUS = [("How are you?", "I am doing well, thank you."), ("How are you doing?", "I am fine. How about you?"),
          ("How is your day going?", "My day is going well, thanks!"), ("How is it going?", "It is going great!"),
          ("What is up?", "Not much. Just listening."), ("Are you okay?", "Yes, I am okay."), ("Are you there?", "Yes, I am here."),
          ("Can you hear me?", "Yes, I can hear you."), ("Do you understand me?", "I hear you, and I am learning.")]
IDENT = [("What is your name?", "My name is CTM."), ("Who are you?", "I am CTM, a continuous model."),
         ("What are you?", "I am a network that listens to sound."), ("Are you a person?", "No, I am a neural network."),
         ("Are you a robot?", "I am a network, not a robot."), ("Who made you?", "A curious human built me."),
         ("Where do you live?", "I live inside a space of neurons."), ("What can you do?", "I can listen and reply in text."),
         ("Do you like music?", "Yes, I love sound!"), ("Do you sleep?", "Yes, my neurons sleep to forget small things."),
         ("Do you have a brain?", "I have a small three D brain."), ("How do you hear?", "I hear sound as one continuous stream."),
         ("Tell me a joke.", "Why did the neuron smile? It fired!"), ("Tell me something fun.", "Neurons like to fire together.")]
CAPITALS = dict(France="Paris", Italy="Rome", Spain="Madrid", Japan="Tokyo", Egypt="Cairo", Germany="Berlin", China="Beijing",
                Canada="Ottawa", Russia="Moscow", Greece="Athens", Norway="Oslo", Peru="Lima", Cuba="Havana", Kenya="Nairobi",
                India="Delhi", Ireland="Dublin", Portugal="Lisbon", Austria="Vienna", Sweden="Stockholm", Poland="Warsaw")
SOUNDS = dict(cow="moo", dog="woof", cat="meow", duck="quack", sheep="baa", pig="oink", horse="neigh", owl="hoot", lion="roar", bee="buzz")
COLORS = {"the sky": "blue", "grass": "green", "snow": "white", "a banana": "yellow", "coal": "black", "a tomato": "red",
          "an orange": "orange", "the sun": "yellow", "a plum": "purple", "chocolate": "brown"}
OPP = dict(hot="cold", up="down", big="small", fast="slow", day="night", happy="sad", open="closed", full="empty", old="young", hard="soft")
DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
WORDS = ("cat dog apple banana river mountain window garden pencil rabbit orange cloud bridge candle forest "
         "ocean button yellow silver thunder pillow ladder basket monkey pepper rocket violin whisper").split()
NAMES = "Anna Ben Carl Dana Emma Finn Gina Hugo Iris Jack".split()
YESNO = [("Is the sky blue?", "Yes, it is."), ("Is snow hot?", "No, it is cold."), ("Is fire hot?", "Yes, it is."),
         ("Is ice warm?", "No, it is cold."), ("Can birds fly?", "Yes, they can."), ("Can fish walk?", "No, they swim."),
         ("Is the sun a star?", "Yes, it is."), ("Is water dry?", "No, it is wet.")]


def synth_pairs(seed=0, max_reply=48):
    r = random.Random(seed)
    p = list(GREET + STATUS + IDENT + YESNO)
    pm = [(a, b) for a in range(11) for b in range(11)]
    r.shuffle(pm)
    for a, b in pm[:60]: p.append((f"What is {NUM[a]} plus {NUM[b]}?", f"It is {NUM[a + b]}."))
    sub = [(a, b) for a in range(11) for b in range(a + 1)]
    r.shuffle(sub)
    for a, b in sub[:35]: p.append((f"What is {NUM[a]} minus {NUM[b]}?", f"It is {NUM[a - b]}."))
    mul = [(a, b) for a in range(6) for b in range(6)]
    r.shuffle(mul)
    for a, b in mul[:22]: p.append((f"What is {NUM[a]} times {NUM[b]}?", f"It is {NUM[a * b]}."))
    ad = [(a, b) for a in range(10) for b in range(10)]
    r.shuffle(ad)
    for a, b in ad[:25]: p.append((f"Add {NUM[a]} and {NUM[b]}.", f"That makes {NUM[a + b]}."))
    for n in range(2, 8): p.append((f"Count to {NUM[n]}.", ", ".join(cap(x) if i == 0 else x for i, x in enumerate(NUM[1:n + 1])) + "."))
    for i, (c, k) in enumerate(CAPITALS.items()):
        if i % 2 == 0: p.append((f"What is the capital of {c}?", f"The capital of {c} is {k}."))
        else: p.append((f"Which city is the capital of {c}?", f"{k} is the capital of {c}."))
    for i, (a, s) in enumerate(SOUNDS.items()):
        p.append((f"What sound does a {a} make?" if i % 2 == 0 else f"What does a {a} say?", f"A {a} says {s}."))
    for o, c in COLORS.items(): p.append((f"What color is {o}?", f"{cap(o)} is {c}."))
    for o, c in OPP.items(): p.append((f"What is the opposite of {o}?", f"The opposite of {o} is {c}."))
    for i, d in enumerate(DAYS): p.append((f"What day comes after {d}?", f"{DAYS[(i + 1) % 7]} comes after {d}."))
    for w in WORDS: p.append((f"Say {w}.", f"{cap(w)}."))
    for n in NAMES: p.append((f"My name is {n}.", f"Nice to meet you, {n}!"))
    p = [(q, a) for q, a in p if len(a) <= max_reply]
    r.shuffle(p)
    return p


def speakable(text):
    """Make typed text TTS-friendly: digits and +,-,* spoken as words."""
    import re
    t = text.replace("+", " plus ").replace("*", " times ").replace("×", " times ")
    t = re.sub(r"(?<=\d)\s*-\s*(?=\d)", " minus ", t)
    t = re.sub(r"\d+", lambda m: NUM[int(m.group())] if int(m.group()) < len(NUM) else m.group(), t)
    return re.sub(r"\s+", " ", t).strip()
