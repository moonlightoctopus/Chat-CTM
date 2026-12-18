"""MATH SCHOOL: the arithmetic-like skills (sums, take-aways, doubles, one more / one less, odd or even) on EVERY operand combination, with many wordings.
Train = the combinations the normal world also practises (not held out by chat_synth8) in many lead-in / template wordings, minus a few lead-ins kept back.
test_unseen = the same combinations in the kept-back lead-ins (new phrasing).  test_held = combinations that are NEVER practised anywhere (real computation).
Replies are the usual short plain words (chat_synth12.short)."""
import random
import chat_synth7, chat_synth8, chat_synth12
from chat_synth2 import cap

KINDS = ("sum2", "minus", "double", "after", "before", "oddeven")
LEADS = list(chat_synth7.LEAD); TAILS = list(chat_synth7.TAIL)
KEPT = LEADS[:4] + TAILS[:1]; TRAIN_LEADS = LEADS[4:] + TAILS[1:]            # wordings held back for the unseen test


def _phrase(r, temps, fill, leads, tails, p_lead=0.55):
    q = r.choice(temps).format(**fill)
    if r.random() < p_lead:
        f = r.choice(leads + tails); q = f.format(q=q[0].lower() + q[1:])
    return q


def _items(held_wanted):
    return [(k, t, rep, ops, fill) for k, t, rep, ops, fill in chat_synth8.items() if k in KINDS and chat_synth8.is_held(k, *ops) == held_wanted]


def train_pairs(per_fact=24, seed=5):
    r = random.Random(seed); out, seen = [], set()
    for k, temps, rep, ops, fill in _items(False):
        n = 0; tries = 0
        while n < per_fact and tries < per_fact * 6:
            tries += 1; q = _phrase(r, temps, fill, TRAIN_LEADS, [])
            if q in seen: continue
            seen.add(q); out.append((q, chat_synth12.short(k, q, rep))); n += 1
    r.shuffle(out); return out


def unseen_pairs(per_fact=2, seed=6):
    r = random.Random(seed); out, seen = [], set()
    for k, temps, rep, ops, fill in _items(False):
        for _ in range(per_fact):
            base = r.choice(temps).format(**fill); q = r.choice(KEPT).format(q=base[0].lower() + base[1:])
            if q not in seen: seen.add(q); out.append((q, chat_synth12.short(k, q, rep)))
    r.shuffle(out); return out


def held_pairs(per_fact=2, seed=7):
    r = random.Random(seed); out, seen = [], set()
    for k, temps, rep, ops, fill in _items(True):
        for _ in range(per_fact):
            q = _phrase(r, temps, fill, TRAIN_LEADS, [], 0.4)
            if q not in seen: seen.add(q); out.append((q, chat_synth12.short(k, q, rep)))
    r.shuffle(out); return out


if __name__ == "__main__":
    for nm, f in (("train", train_pairs), ("unseen", unseen_pairs), ("held", held_pairs)):
        p = f(); print(nm, len(p), p[:4])
    print("distinct replies", len({a for _, a in train_pairs()}))
