"""stream.fitness_eval's scoring rules and own_letters, on a scripted stand-in brain (it says exactly the letters it is told to)."""

import pytest
import torch
from torch import nn

import stream as S_

QUIET, NONE, LAT, S = S_.QUIET, S_.NONE, S_.LATENCY, S_.S
SIL = torch.zeros(1, 40)


class Scripted(nn.Module):
    def __init__(self, script):
        super().__init__()
        self.w = nn.Parameter(torch.ones(1))
        self.script, self.t = script, -1

    def zero_state(self, B, like):
        return like.new_zeros(B, 4), like.new_zeros(B, 1)

    def step(self, x, h, mel_t, fb):
        self.t += 1
        return torch.tanh(x * self.w), h

    def speak_logits(self, x):
        out = torch.zeros(x.shape[0], 257)
        out[:, QUIET] = 1.0
        for b, sc in enumerate(self.script):
            if self.t in sc:
                out[b, QUIET] = 0.0
                out[b, ord(sc[self.t])] = 1.0
        return out


def item(reply, say):
    return (torch.zeros(10, 40), reply, say)


def run(items, spoken, **kw):
    """fitness_eval over ONE stream of these items (group = len(items)); `spoken` is what the stand-in says for each answer"""
    ss = S_.make_stream(items, SIL, len(items), S_._Seq(items, 0), splice=False)
    sc = {}
    for (_, pend, _, _, _), letters in zip(ss[3], spoken, strict=True):
        for i, c in enumerate(letters):
            sc[pend + LAT + i * S] = c
    m = Scripted([sc])
    res = S_.fitness_eval(m, items, SIL, "cpu", reps=1, group=len(items), **kw)
    return res


def test_exact_answers_score_one_and_empty_ones_zero_and_the_detail_lists_say_why():
    items = [item("ab", "say ab"), item("cd", "say cd")]
    assert run(items, ["ab", "cd"]) == (1.0, 1.0)
    assert run(items, ["", ""]) == (0.0, 0.0)
    ex, sim = run(items, ["ab", "xy"])
    assert ex == 0.5 and sim == pytest.approx(0.5)
    assert S_.EACHD == [("say ab", "ab", "ab"), ("say cd", "cd", "xy")]
    assert S_.EACH == [(0, 1.0), (0, 0.0)]


def test_skip_leaves_listed_replies_out_of_the_score():
    items = [item("okay", "hello"), item("cd", "say cd")]
    assert run(items, ["", "cd"], skip=("okay",)) == (1.0, 1.0)
    assert [d[1] for d in S_.EACHD] == ["cd"]


def test_a_letter_said_twice_in_a_row_is_one_letter_but_a_pause_makes_two():
    items = [item("aa", "say aa")]
    assert run(items, ["aa"]) == (1.0, 1.0)  # S moments apart, with quiet between: two letters


def test_chain_answers_count_when_the_last_word_is_right_and_report_whole_chains(monkeypatch):
    monkeypatch.setattr(S_, "COT_MAP", {"x": "y"})
    items = [item("two plus three five", "what is two plus three")]
    assert run(items, ["two plus three five"]) == (1.0, 1.0) and S_.CHAIN == [1, 1, 1]
    ex, sim = run(items, ["two plus nine five"])
    assert ex == 1.0 and S_.CHAIN == [1, 1, 0] and sim < 1.0  # the verdict is right, the working was not
    assert run(items, ["two plus three six"])[0] == 0.0 and S_.CHAIN == [1, 0, 0]


def test_a_looked_up_fact_with_a_yes_no_verdict_counts_on_the_verdict(monkeypatch):
    monkeypatch.setattr(S_, "COT_MAP", {"x": "y"})
    items = [item("the cat is red yes", "is the cat red")]
    assert run(items, ["he is red yes"])[0] == 1.0
    assert run(items, ["he is red no"])[0] == 0.0


def test_without_a_cot_map_the_whole_reply_must_match():
    items = [item("the cat is red yes", "is the cat red")]
    assert run(items, ["he is red yes"])[0] == 0.0


def test_group_splits_the_items_into_streams_scored_together():
    items = [item("ab", "say ab"), item("cd", "say cd"), item("ef", "say ef")]
    m = Scripted([{}, {}])
    ex, sim = S_.fitness_eval(m, items, SIL, "cpu", reps=1, group=2)
    assert (ex, sim) == (0.0, 0.0) and len(S_.EACH) == 3 and [e[0] for e in S_.EACH] == [0, 0, 1]


def test_the_stand_in_eyes_branch_keeps_frames_wide(monkeypatch):
    monkeypatch.setattr(S_, "EYES", {"items": [], "p": 0.0})
    items = [item("ab", "say ab")]
    assert run(items, ["ab"]) == (1.0, 1.0)


# ---- own_letters -----------------------------------------------------------------------------------------------------------------
def letter_row(start, letter, n=20):
    tg = torch.full((1, n), QUIET)
    fb = torch.full((1, n), NONE)
    tg[0, start : start + S - 1] = letter
    fb[0, start + 1 : start + 1 + S] = letter
    return fb, tg


def test_own_letters_swaps_the_echo_for_the_letter_it_chose():
    fb, tg = letter_row(2, 97)
    said = torch.full((1, 20), QUIET)
    said[0, 2] = 122  # it chose "z" at the moment the letter was due
    out = S_.own_letters(fb, tg, said, 1.0, S)
    assert out[0, 3 : 3 + S].tolist() == [122] * S and out[0, 2] == NONE and out[0, 3 + S] == NONE
    assert fb[0, 3] == 97  # the input is not modified


def test_own_letters_keeps_the_correct_letter_when_it_stayed_quiet_or_share_is_zero():
    fb, tg = letter_row(2, 97)
    quiet = torch.full((1, 20), QUIET)
    assert torch.equal(S_.own_letters(fb, tg, quiet, 1.0, S), fb)
    said = torch.full((1, 20), 122)
    assert torch.equal(S_.own_letters(fb, tg, said, 0.0, S), fb)


def test_own_letters_only_swaps_letters_that_are_due_not_the_rest_of_the_row():
    fb, tg = letter_row(2, 97)
    said = torch.full((1, 20), 122)
    out = S_.own_letters(fb, tg, said, 1.0, S)
    assert (out[0, 3 : 3 + S] == 122).all()
    assert (out[0, :2] == NONE).all() and (out[0, 3 + S :] == NONE).all()
