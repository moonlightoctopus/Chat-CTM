"""Chat set v10: a much WIDER small world - conversation, many facts, word games - with short replies (no worked steps, no echo).
Why: v6/v8 were ~7,500 different exercises that were mostly number comparison; the net memorised them and had nothing to say to 'Hi!'.
Here every category has dozens to hundreds of distinct items and several wordings, so the content itself is varied (not only the lead-in).
Exam / skill prompts are never excluded here (this pool is for talking); numbers skills come from chat_synth8 via chat_synth11."""
import random, zlib
from chat_synth2 import NUM, cap

NAMES = "Anna Ben Carl Dana Eve Finn Gina Hugo Ivy Jack Kate Liam Maya Noah Olga Paul Quinn Rosa Sam Tina Uma Vic Wendy Xavier Yara Zack Amy Bob Cora Dan Ella Fred Grace Hank Iris Jon Kim Leo Mia Ned Opal Pete Rita Sue Tom Una Viv Will Zoe".split()
FEEL = {"happy": "I am glad you are happy.", "sad": "I am sorry you are sad.", "tired": "You should get some rest.", "hungry": "I hope you can eat soon.", "bored": "Let us talk, then.",
        "angry": "I hope you feel better soon.", "excited": "That sounds like fun.", "sleepy": "Sweet dreams soon.", "cold": "Try a warm coat.", "hot": "Try some cool water.",
        "nervous": "Take a deep breath.", "proud": "That is great to hear.", "lonely": "I am here with you.", "busy": "I hope it goes well.", "well": "That is good to hear.", "fine": "Good, I am glad."}
LIKES = "pizza music dogs cats books rain snow summer tea cake football painting trains birds stars games bread soup the sea the moon flowers apples songs maps puzzles toys".split()
ANIMALS = {"cow": ("moo", "four", "brown"), "dog": ("woof", "four", "brown"), "cat": ("meow", "four", "grey"), "duck": ("quack", "two", "white"), "sheep": ("baa", "four", "white"), "pig": ("oink", "four", "pink"),
           "horse": ("neigh", "four", "brown"), "frog": ("ribbit", "four", "green"), "lion": ("roar", "four", "gold"), "bee": ("buzz", "six", "yellow"), "bird": ("tweet", "two", "blue"),
           "mouse": ("squeak", "four", "grey"), "owl": ("hoot", "two", "brown"), "snake": ("hiss", "no", "green"), "goat": ("meh", "four", "white"), "hen": ("cluck", "two", "red"),
           "ant": ("nothing", "six", "black"), "spider": ("nothing", "eight", "black"), "fish": ("nothing", "no", "orange"), "crow": ("caw", "two", "black")}
COLORS = {"the sky": "blue", "grass": "green", "snow": "white", "a banana": "yellow", "coal": "black", "a lemon": "yellow", "an orange": "orange", "blood": "red", "the sun": "yellow",
          "a tomato": "red", "the sea": "blue", "milk": "white", "a leaf": "green", "chocolate": "brown", "a plum": "purple", "a carrot": "orange", "a cloud": "white", "ice": "clear", "a rose": "red", "mud": "brown"}
CAPS = {"France": "Paris", "Italy": "Rome", "Spain": "Madrid", "Japan": "Tokyo", "Canada": "Ottawa", "Egypt": "Cairo", "Germany": "Berlin", "Norway": "Oslo", "Greece": "Athens", "Russia": "Moscow",
        "China": "Beijing", "India": "Delhi", "Peru": "Lima", "Cuba": "Havana", "Kenya": "Nairobi", "Ireland": "Dublin", "Austria": "Vienna", "Portugal": "Lisbon", "Sweden": "Stockholm", "Poland": "Warsaw"}
OPP = {"hot": "cold", "up": "down", "big": "small", "fast": "slow", "day": "night", "open": "closed", "happy": "sad", "old": "young", "hard": "soft", "wet": "dry", "full": "empty", "light": "dark",
       "in": "out", "high": "low", "long": "short", "early": "late", "good": "bad", "near": "far", "loud": "quiet", "thick": "thin", "heavy": "light", "left": "right", "front": "back", "win": "lose", "buy": "sell"}
KINDS = {"animal": "dog cat cow horse lion frog duck bee owl snake fish bird mouse sheep pig goat hen ant spider crow".split(),
         "fruit": "apple banana orange lemon plum pear grape peach cherry melon mango".split(),
         "color": "red blue green yellow black white pink purple orange brown grey".split(),
         "vehicle": "car bus train bike boat plane truck ship van tram".split(),
         "food": "bread cake soup rice cheese pizza pasta egg butter jam".split(),
         "tool": "hammer saw spoon knife drill spade brush needle".split(),
         "body part": "hand foot head arm leg nose ear eye knee finger".split(),
         "month": "January February March April May June July August September October November December".split(),
         "season": "spring summer autumn winter".split()}
WORDS = sorted({w for v in KINDS.values() for w in v} | set(ANIMALS) | {"book", "tree", "house", "moon", "star", "sun", "rain", "wind", "door", "road", "lamp", "bell", "ring", "gold", "ship", "hill", "lake", "farm", "milk", "salt"})
DAYS = "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()
MONTHS = KINDS["month"]
GREETS = ["Hi", "Hello", "Hey", "Hiya", "Howdy", "Good morning", "Good afternoon", "Good evening", "Greetings", "Hi there", "Hello there", "Hey there"]
GREET_R = {"Good morning": ["Good morning!", "Good morning to you!"], "Good afternoon": ["Good afternoon!", "A good afternoon to you!"], "Good evening": ["Good evening!", "Good evening to you!"]}
BYES = ["Goodbye", "Bye", "See you later", "See you soon", "Good night", "Take care", "Bye bye", "Farewell"]
BYE_R = {"Good night": ["Good night! Sleep well.", "Sleep well!"], "Take care": ["You too!", "I will. You take care too."]}
THANKS = ["Thank you", "Thanks", "Thanks a lot", "Many thanks", "Thank you very much", "Cheers"]
SORRY = ["Sorry", "I am sorry", "My mistake", "Excuse me", "Pardon me"]


def det(key, opts): return opts[zlib.crc32(key.encode()) % len(opts)]      # the SAME key always gets the SAME reply (wording varies by seed, the answer to an intent must not)


def gen(seed=0, max_reply=140):
    r = random.Random(seed)
    P = []
    add = lambda k, q, a: P.append((k, q, a))
    pick = r.choice
    for g in GREETS:
        for end in ("!", ".", "?"):
            if end == "?" and g not in ("Hello", "Hi", "Hey"): continue
            add("greet", f"{g}{end}", det(g, GREET_R.get(g, ["Hello!", "Hi there!", "Hey! Nice to hear you.", "Hello to you too!"])))
    for b in BYES:
        add("bye", b + pick(["!", "."]), det(b, BYE_R.get(b, ["Goodbye!", "Bye!", "See you soon!", "Goodbye for now."])))
    for t in THANKS: add("polite", t + pick(["!", "."]), det(t, ["You are welcome!", "Happy to help.", "Any time!", "No problem."]))
    for s in SORRY: add("polite", s + pick(["!", "."]), det(s, ["That is okay.", "No problem at all.", "Do not worry."]))
    for q in ["How are you?", "How are you doing?", "How are you today?", "How is it going?", "How is your day?", "How is your day going?", "How do you feel?", "Are you well?", "Are you okay?", "What is up?", "How do you do?", "How have you been?", "Are you doing well?", "Are you good?"]:
        add("status", q, "I am doing well, thank you.")
    for q in ["What is your name?", "Who are you?", "What are you?", "What should I call you?", "Tell me your name.", "Can you tell me your name?", "What do they call you?", "May I know your name?"]:
        add("ident", q, ("My name is CTM." if ("name" in q.lower() or "call" in q.lower()) else "I am CTM."))
    for q, a in [("Are you a person?", "No, I am a neural network."), ("Are you a robot?", "I am a network, not a robot."), ("Are you a human?", "No, I am a network."), ("Are you real?", "I am a real network."),
                 ("Who made you?", "A curious human built me."), ("Can you hear me?", "Yes, I hear you."), ("Can you talk?", "I can write words back."), ("Do you speak?", "I listen and I write."),
                 ("Are you smart?", "I am learning."), ("Are you alive?", "No, I am a network."), ("Do you sleep?", "No, but I do rest when I am idle."), ("Can you help me?", "I will try to help."),
                 ("Do you like me?", "Yes, you are nice."), ("Are you my friend?", "Yes, I am your friend."), ("Where are you?", "I am inside the computer."), ("What can you do?", "I can listen and answer.")]:
        add("ident", q, a)
    for f, a in FEEL.items():
        add("feel", pick(["I am {f}.", "I feel {f}.", "I am so {f}.", "Today I am {f}."]).format(f=f), a)
    for n in NAMES:
        add("name", pick(["My name is {n}.", "I am {n}.", "I am called {n}.", "Call me {n}.", "Hi, I am {n}.", "Hello, my name is {n}."]).format(n=n), det(n, ["Nice to meet you, {n}!", "Hello, {n}! Nice to meet you.", "Hi {n}!"]).format(n=n))
    for x in LIKES: add("like", pick(["I like {x}.", "I love {x}.", "I really like {x}."]).format(x=x), det(x, ["That sounds nice.", "I like that too.", "That is a good thing to like."]))
    for x in LIKES: add("like", pick(["Do you like {x}?", "Do you love {x}?", "Is {x} nice?"]).format(x=x), det(x + "?", ["Yes, I like {x}.", "I think {x} is nice."]).format(x=x))
    for a, (snd, legs, col) in ANIMALS.items():
        art = "an" if a[0] in "aeiou" else "a"
        if snd != "nothing": add("animal", pick(["What does {art} {a} say?", "What sound does {art} {a} make?", "How does {art} {a} sound?"]).format(a=a, art=art), f"{cap(art)} {a} says {snd}.")
        add("animal", pick(["How many legs does {art} {a} have?", "How many legs has {art} {a} got?"]).format(a=a, art=art), f"{cap(art)} {a} has {legs} legs." if legs != "no" else f"{cap(art)} {a} has no legs.")
        add("animal", pick(["Is {art} {a} an animal?", "Is {art} {a} a living thing?"]).format(a=a, art=art), "Yes, it is an animal.")
        add("animal", f"What color is {art} {a}?", f"{cap(art)} {a} is often {col}.")
    for k, ws in KINDS.items():
        for w in ws:
            art = "an" if w[0] in "aeiouAEIOU" else "a"
            q = pick(["Is {w} {k}?", "Is {w} a kind of {k}?"]).format(w=(w if k in ("month", "season", "color") else f"{art} {w}"), k=(f"a {k}" if k not in ("animal",) else "an animal"))
            add("kind", q, "Yes, it is.")
        others = [(k2, w2) for k2, ws2 in KINDS.items() if k2 != k for w2 in ws2]
        for _ in range(len(ws)):
            k2, w2 = pick(others); art = "an" if w2[0] in "aeiouAEIOU" else "a"
            q = f"Is {w2 if k2 in ('month', 'season', 'color') else art + ' ' + w2} {('a ' + k) if k != 'animal' else 'an animal'}?"
            add("kind", q, f"No, it is {('a ' + k2) if k2 != 'animal' else 'an animal'}." if k2 not in ("month", "season", "color") else f"No, it is {('a ' + k2)}.")
    for th, c in COLORS.items():
        add("color", pick(["What color is {t}?", "What is the color of {t}?", "Tell me the color of {t}."]).format(t=th), f"{cap(th)} is {c}.")
    for c, cp in CAPS.items():
        add("capital", pick(["What is the capital of {c}?", "Tell me the capital of {c}.", "{c} has what capital?"]).format(c=c), f"The capital of {c} is {cp}.")
        c2 = pick([x for x in CAPS if x != c])
        add("capital", f"Is {cp} the capital of {c}?", "Yes, it is.")
        add("capital", f"Is {CAPS[c2]} the capital of {c}?", f"No, the capital of {c} is {cp}.")
    for o, p in OPP.items():
        add("opposite", pick(["What is the opposite of {o}?", "What is the opposite word of {o}?", "Tell me the opposite of {o}."]).format(o=o), f"The opposite of {o} is {p}.")
        add("opposite", pick(["What is the opposite of {p}?"]).format(p=p), f"The opposite of {p} is {o}.")
    for i, d in enumerate(DAYS):
        add("calendar", pick(["What day comes after {d}?", "What day is after {d}?", "What day follows {d}?"]).format(d=d), f"{DAYS[(i + 1) % 7]}.")
        add("calendar", pick(["What day comes before {d}?", "What day is before {d}?"]).format(d=d), f"{DAYS[(i - 1) % 7]}.")
    for i, m in enumerate(MONTHS):
        add("calendar", f"What month comes after {m}?", f"{MONTHS[(i + 1) % 12]}.")
        add("calendar", f"What month comes before {m}?", f"{MONTHS[(i - 1) % 12]}.")
        add("calendar", pick(["Which month is number {n}?", "What is month number {n}?"]).format(n=NUM[i + 1]), f"{m}.")
    add("calendar", "How many days are in a week?", "There are seven days in a week.")
    add("calendar", "How many months are in a year?", "There are twelve months in a year.")
    add("calendar", "How many seasons are there?", "There are four seasons.")
    for w in WORDS:
        add("word", pick(["Say {w}.", "Repeat after me: {w}.", "Please say {w}.", "Can you say {w}?"]).format(w=w), f"{cap(w)}.")
        add("word", pick(["Spell {w}.", "How do you spell {w}?", "Please spell {w}."]).format(w=w), ", ".join(w) + ".")
        add("word", pick(["How many letters are in {w}?", "How many letters does {w} have?"]).format(w=w), f"{cap(w)} has {NUM[len(w)]} letters.")
        add("word", pick(["What letter does {w} start with?", "What is the first letter of {w}?"]).format(w=w), f"{cap(w)} starts with {w[0]}.")
    for t in ["It is a nice day.", "It is raining.", "The sun is out.", "I am at home.", "I have a dog.", "I have a cat.", "I like to read.", "I am going to school.", "I am going to work.", "I went for a walk."]:
        add("talk", t, det(t, ["That sounds good.", "I see. Tell me more.", "Nice. I am listening.", "Oh, I see."]))
    for q in ["What time is it?", "What is the weather?", "Is it raining?", "What is today's date?", "Where do you live?", "How old are you?", "What is your favorite color?", "What is your favorite food?"]:
        add("unknown", q, det(q, ["I do not know that.", "I cannot tell that, sorry.", "I am not sure."]))
    for g in ["Good day", "Yo", "Hi hi", "Hello friend", "Hello, CTM", "Hi, CTM", "Hey, CTM", "Greetings, friend", "Nice to see you", "Long time no see", "Hello again", "Hi again", "Hello everyone", "Hey friend"]:
        for end in ("!", "."): add("greet", f"{g}{end}", det(g, ["Hello!", "Hi there!", "Hey! Nice to hear you.", "Hello to you too!"]))
    for q in ["How are things?", "How have you been?", "How is everything?", "Are you having a good day?", "What is going on?", "How is life?", "How are you feeling?", "Is everything okay?", "How is your day so far?",
              "How are you feeling today?", "Are you doing alright?", "How are you getting on?", "How is it going today?", "How goes it?"]:
        add("status", q, "I am doing well, thank you.")
    for q in ["Do you have a name?", "Tell me who you are.", "Introduce yourself.", "What do I call you?", "Who am I talking to?", "Who is this?", "What kind of thing are you?", "What exactly are you?", "Tell me about yourself.", "What is your name again?"]:
        add("ident", q, "My name is CTM." if ("name" in q.lower() or "call" in q.lower()) else "I am CTM.")
    out, seen = [], set()
    for k, q, a in P:
        if q not in seen and len(a) <= max_reply: seen.add(q); out.append((k, q, a))
    r.shuffle(out)
    return out


def synth_pairs(seed=0, max_reply=140): return [(q, a) for _, q, a in gen(seed, max_reply)]


if __name__ == "__main__":
    from collections import Counter
    allp = {(q, a) for sd in range(1, 41) for _, q, a in gen(sd)}
    print("distinct prompt/reply pairs over 40 seeds:", len(allp), " distinct prompts:", len({q for q, _ in allp}), " distinct replies:", len({a for _, a in allp}))
    g = gen(1); print(len(g), Counter(k for k, _, _ in g).most_common()); [print(x) for x in g[:8]]
