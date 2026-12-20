"""Tests for stream.fitness_eval: it must score without building an autograd graph, and score a known case right.
python test_stream.py      (CPU only, no data files)"""
import torch
import torch.nn as nn

import stream as S_

QUIET, LAT, S = S_.QUIET, S_.LATENCY, S_.S


class Scripted(nn.Module):
    """Stand-in brain with a trainable parameter.  It says, per stream, the letters in `script[b]` at the moments given there."""
    def __init__(self, script):
        super().__init__()
        self.w = nn.Parameter(torch.ones(1))
        self.script, self.t = script, -1
        self.grad_in_step, self.last_x = [], None

    def zero_state(self, B, like): return like.new_zeros(B, 4), like.new_zeros(B, 1)

    def step(self, x, h, mel_t, fb):
        self.grad_in_step.append(torch.is_grad_enabled()); self.t += 1
        x = torch.tanh(x * self.w + 0.01 * mel_t[:, :1])           # depends on w: carries a graph when grads are on
        self.last_x = x
        return x, h

    def speak_logits(self, x):
        out = torch.zeros(x.shape[0], 257); out[:, QUIET] = 1.0
        for b, sc in enumerate(self.script):
            if self.t in sc: out[b, QUIET] = 0.0; out[b, ord(sc[self.t])] = 1.0
        return out


def mel(n): return torch.zeros(n, 40)


sil = torch.zeros(1, 40)
items = [(mel(10), "ab", "say ab"), (mel(10), "cd", "say cd")]
RIGHT, WRONG = "ab", "cx"


def script_for(spoken):
    """Moments at which the answers are spoken, read off the same seeded stream fitness_eval builds (group of 2, rep 0 -> seed 0)."""
    ss = S_.make_stream(items, sil, len(items), S_._Seq(items, 0), splice=False)
    sc = {}
    for (p0, pend, rend, reply, say), letters in zip(ss[3], spoken):
        for i, c in enumerate(letters): sc[pend + LAT + i * S] = c
    return [sc]


def run(spoken, outer_grad=True):
    m = Scripted(script_for(spoken)); m.train()
    with torch.set_grad_enabled(outer_grad):
        res = S_.fitness_eval(m, items, sil, "cpu", reps=1, group=2)
        after = torch.is_grad_enabled()
    return m, res, after


# 1. no graph is built: grad is off inside every step and the carried state has no history
m, (ex, sim), after = run([RIGHT, WRONG])
assert m.grad_in_step and not any(m.grad_in_step), "m.step ran with grad mode on"
assert not m.last_x.requires_grad and m.last_x.grad_fn is None, "state carries autograd history"
print("1. ok: no autograd graph during scoring (%d steps)" % len(m.grad_in_step))

# 2. grad mode and train mode are put back
assert after is True and m.training is True
_, _, after = run([RIGHT, WRONG], outer_grad=False)
assert after is False, "an outer no_grad must stay off"
print("2. ok: grad mode and train mode restored")

# 3. known case: first answer exact, second one letter off -> exact .5, letter match (1 + .5) / 2
assert (ex, sim) == (0.5, 0.75), (ex, sim)
m, (ex, sim), _ = run([RIGHT, "cd"]); assert (ex, sim) == (1.0, 1.0), (ex, sim)
m, (ex, sim), _ = run(["", ""]); assert (ex, sim) == (0.0, 0.0), (ex, sim)
print("3. ok: exact and letter match correct on a tiny known case")
