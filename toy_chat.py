"""Tiny scripted chat set for validating the text->speech->CTM->text pipeline."""
W = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight"]

def toy_pairs():
    p = []
    for a in range(5):
        for b in range(5):
            p.append((f"what is {W[a]} plus {W[b]}", W[a + b]))
    p += [("hello", "hello"), ("hi there", "hi"), ("good morning", "good morning"), ("good night", "sleep well"),
          ("how are you", "i am fine"), ("what is your name", "i am ctm"), ("thank you", "you are welcome")]
    for c, k in [("france", "paris"), ("italy", "rome"), ("spain", "madrid"), ("japan", "tokyo"), ("egypt", "cairo")]:
        p.append((f"what is the capital of {c}", k))
    p += [("what color is the sky", "blue"), ("what color is grass", "green"), ("what color is snow", "white")]
    for w in ["cat", "dog", "apple", "banana", "river"]:
        p.append((f"say {w}", w))
    return p
