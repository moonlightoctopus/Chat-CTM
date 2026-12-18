p = "stream.py"; s = open(p, encoding="utf8", newline="").read()
def rep(a, b):
    global s
    assert s.count(a) == 1, a
    s = s.replace(a, b)
rep('ap.add_argument("--recall_multi", type=float,', 'ap.add_argument("--keep", type=float, default=0.0, help="share of the way every connection is pulled back to its STARTING value after each step (protects what the starting model knows; parts new in this run are left free)"); ap.add_argument("--recall_multi", type=float,')
old = "        scaler.step(opt); scaler.update()\n"
if "\r\n" in s: old = old.replace("\n", "\r\n")
nl = "\r\n" if "\r\n" in s else "\n"
rep(old, old + "        if a.keep > 0:" + nl + "            if it0_keep is None:" + nl
    + "                nk_ = [(p_, w_) for (n_, p_), w_ in zip(m.named_parameters(), w0_) if not (new_part_ is not None and new_part_(n_))]; it0_keep = ([p_ for p_, _ in nk_], [w_ for _, w_ in nk_])" + nl
    + '                print(f"KEEPING what the start model knows: {len(it0_keep[0])} of {len(params)} tensors are pulled back by {a.keep:g} per step", flush=True)' + nl
    + "            with torch.no_grad(): torch._foreach_lerp_(it0_keep[0], it0_keep[1], a.keep)" + nl)
rep("    had_ = {k_.split", "    new_part_ = None" + nl + "    had_ = {k_.split") if False else None
open(p, "w", encoding="utf8", newline="").write(s)
