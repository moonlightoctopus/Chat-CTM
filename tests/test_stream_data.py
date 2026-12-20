"""stream.py's data side: building streams from recordings, the word-school / picking / memory exercises, the training-aid rows, loading, growing."""

import random
import subprocess
from types import SimpleNamespace

import pytest
import torch

import stream as S_

NONE, QUIET, LAT, S = S_.NONE, S_.QUIET, S_.LATENCY, S_.S
SIL = torch.zeros(1, 40)
GLOBALS = ("SPLICE", "ECHO", "PICK", "RECALL", "EYES", "STRIDE", "COT_MAP", "OPS_MAP", "OPS_SHORT", "CORRUPT_P", "CHAIN_POOL", "GAP_SCALE", "TCAP", "LATENCY", "S")


@pytest.fixture(autouse=True)
def keep_globals(monkeypatch):
    """every test may change stream.py's module settings; they are put back afterwards"""
    for name in GLOBALS:
        monkeypatch.setattr(S_, name, getattr(S_, name))


def item(n, reply, say, val=1.0):
    return (torch.full((n, 40), val), reply, say)


ITEMS = [item(6, "ab", "say ab", 1.0), item(8, "cd", "say cd", 2.0)]


def mel_bank(words, lens=(6, 9)):
    return {w: [torch.randn(n, 40) for n in lens] for w in words}


# ---- make_stream / batch -------------------------------------------------------------------------------------------------
def test_make_stream_lays_out_prompt_then_the_letters_it_must_say():
    mel, fb, tg, wins = S_.make_stream(ITEMS, SIL, 2, S_._Seq(ITEMS, 5), splice=False)
    assert len(mel) == len(fb) == len(tg) and mel.shape[1] == 40 and len(wins) == 2
    for (p0, pend, rend, reply, say), it in zip(wins, ITEMS, strict=True):
        assert (pend - p0, reply, say) == (len(it[0]), it[1], it[2])
        assert rend - pend == LAT + len(reply) * S + 8
        for i, c in enumerate(reply.encode("latin1")):
            s0 = pend + LAT + i * S
            assert tg[s0 : s0 + S - 1].tolist() == [c] * (S - 1) and tg[s0 + S - 1] == QUIET  # said over S-1 moments, then a quiet one
            assert fb[s0 + 1 : s0 + 1 + S].tolist() == [c] * S  # it hears itself from the next moment
    assert (tg[: wins[0][1]] == QUIET).all() and (fb[: wins[0][1]] == NONE).all()


def test_make_stream_stretch_changes_the_speed_of_the_question():
    long_item = [item(20, "ab", "say ab")]
    plain = {S_.make_stream(long_item, SIL, 1, S_._Seq(long_item, k), splice=False)[3][0][1] - S_.make_stream(long_item, SIL, 1, S_._Seq(long_item, k), splice=False)[3][0][0] for k in range(8)}
    assert plain == {20}
    lengths = {(w := S_.make_stream(long_item, SIL, 1, S_._Seq(long_item, k), stretch=0.4, splice=False)[3][0])[1] - w[0] for k in range(8)}
    assert len(lengths) > 3 and all(12 <= n <= 28 for n in lengths)


def test_make_stream_gap_scale_shrinks_the_dead_air(monkeypatch):
    monkeypatch.setattr(S_, "GAP_SCALE", 0.5)
    _, _, _, wins = S_.make_stream(ITEMS[:1], SIL, 1, S_._Seq(ITEMS[:1], 2), splice=False)
    assert wins[0][0] <= 90 // 2 // S_.STRIDE


def test_make_stream_with_eyes_widens_every_frame_with_a_picture():
    import eyes_world

    eyes = {"items": [(torch.zeros(5, 40), "how many shapes", "count", None)], "p": 1.0}
    mel, _, _, wins = S_.make_stream(ITEMS, SIL, 1, random.Random(4), eyes=eyes)
    assert mel.shape[1] == 40 + 768 and len(wins) == 1
    assert wins[0][4] == "how many shapes" and wins[0][3] in eyes_world.NUM
    assert mel[wins[0][0] : wins[0][1], 40:].abs().sum() > 0  # the question frames carry the picture
    assert mel[: wins[0][0], 40:].abs().sum() == 0  # the gap before it does not


def test_batch_pads_streams_to_the_longest_and_marks_padding_ignored():
    M, FB, TG, wins = S_.batch(ITEMS, SIL, 3, 2)
    T = M.shape[1]
    assert M.shape == (3, T, 40) and FB.shape == TG.shape == (3, T) and len(wins) == 3
    ends = [w[-1][2] for w in wins]
    for b, e in enumerate(ends):
        assert (TG[b, e:] == -100).all() and (FB[b, e:] == NONE).all()
    assert max(ends) == T


def test_batch_with_a_fixed_length_cuts_streams_and_drops_cut_exchanges(monkeypatch):
    monkeypatch.setattr(S_, "TCAP", 60)
    M, FB, TG, wins = S_.batch(ITEMS, SIL, 4, 3)
    assert M.shape[1] == FB.shape[1] == TG.shape[1] == 60
    assert all(w[2] <= 60 for ws in wins for w in ws)


def test_make_stream_in_a_corrupting_world_restates_what_it_said(monkeypatch):
    chain = [item(5, "two plus three five", "what is two plus three")]
    monkeypatch.setattr(S_, "CORRUPT_P", 1.0)
    monkeypatch.setattr(S_, "CHAIN_POOL", {len("two plus three"): [("four plus four", "eight")]})
    _, fb, tg, wins = S_.make_stream(chain, SIL, 1, random, splice=False)
    p0, pend, rend, reply, say = wins[0]
    assert reply == "two plus three eight"  # the working follows what was said
    first = pend + LAT
    heard = bytes(fb[first + 1 : first + 1 + len("four plus four eight") * S : S].tolist()).decode("latin1")
    assert heard == "four plus four eight"


# ---- the memory exercise ---------------------------------------------------------------------------------------------------
def memory_pairs():
    told = item(7, "okay", "my dog is rex")
    asked = item(4, "rex", "what is my dog called")
    told2 = item(7, "okay", "my dog is max")
    asked2 = item(4, "max", "what is my dog called")
    return [(told, asked), (told2, asked2)]


def test_make_stream_memory_practice_tells_then_asks():
    S_.RECALL = {"pairs": memory_pairs(), "p": 1.0}
    _, _, _, wins = S_.make_stream(ITEMS, SIL, 1, random.Random(1))
    says = [w[4] for w in wins]
    assert says[-1] == "what is my dog called" and says[0].startswith("my dog is") and len(wins) >= 2


def test_make_stream_memory_update_asks_about_the_newest_value():
    pairs = [*memory_pairs(), (item(7, "okay", "my cat is tom"), item(4, "tom", "what is my cat called"))]
    S_.RECALL = {"pairs": pairs, "p": 1.0, "update": 1.0, "mix": 1.0}
    checked = 0
    for seed in range(40):
        _, _, _, wins = S_.make_stream(ITEMS, SIL, 1, random.Random(seed))
        says = [w[4] for w in wins]
        dog_tells = [x for x in says if "dog" in x and x.startswith("my")]
        if len(dog_tells) == 2:
            assert says[-1] == "what is my dog called" and wins[-1][3] == dog_tells[-1].split()[-1]
            assert dog_tells[0] != dog_tells[1] and len(says) == 4  # the older fact, the newer one, one other thing, the question
            checked += 1
    assert checked >= 3


def test_make_stream_memory_multi_tells_two_facts_first():
    pairs = [(item(7, "okay", "my dog is rex"), item(4, "rex", "what is my dog called")), (item(7, "okay", "my cat is tom"), item(4, "tom", "what is my cat called"))]
    S_.RECALL = {"pairs": pairs, "p": 1.0, "multi": 1.0, "first": 1.0}
    _, _, _, wins = S_.make_stream(ITEMS, SIL, 1, random.Random(2))
    says = [w[4] for w in wins]
    assert len(wins) == 3 and says[-1].startswith("what is my") and all(s.startswith("my ") for s in says[:2])


# ---- training-aid rows --------------------------------------------------------------------------------------------------------
def test_split_chain_and_is_chain():
    assert S_._split_chain("seven minus three six two five") == ("seven minus three", "six two five")
    assert S_._split_chain("double four eight") == ("double four", "eight")
    assert S_._split_chain("hello there") is None
    assert S_._is_chain("two plus three five") and not S_._is_chain("five") and not S_._is_chain("two plus banana")


def test_cot_maps_a_question_when_a_map_is_loaded(monkeypatch):
    assert S_._cot("q", "r") == "r"
    monkeypatch.setattr(S_, "COT_MAP", {"q": "mapped"})
    assert S_._cot("q", "r") == "mapped" and S_._cot("other", "r") == "r"


@pytest.mark.parametrize(("span", "short", "end"), [("full", False, 100 - 4), ("quiet", False, 10 + LAT), ("full", True, 10 + LAT)])
def test_ops_rows_mark_the_quiet_moments_before_an_answer(monkeypatch, span, short, end):
    monkeypatch.setattr(S_, "OPS_MAP", {"two plus three": ["2", "3"]})
    monkeypatch.setattr(S_, "OPS_SHORT", short)
    wins = [[(0, 10, 100, "five", "two plus three"), (100, 110, 200, "x", "something else")]]
    rb, rt, ta, tb = S_._ops_rows(wins, 1000, SimpleNamespace(aux_span=span))
    r0 = 10 + max(1, LAT - 6)
    assert rt.tolist() == list(range(r0, end)) and set(rb.tolist()) == {0} and set(ta.tolist()) == {2} and set(tb.tolist()) == {3}


def test_ops_rows_empty_when_no_question_is_in_the_map(monkeypatch):
    monkeypatch.setattr(S_, "OPS_MAP", {})
    out = S_._ops_rows([[(0, 10, 100, "five", "q")]], 1000, SimpleNamespace(aux_span="full"))
    assert all(len(x) == 0 for x in out)


def test_look_rows_note_where_in_the_sound_each_reply_letter_was_heard():
    say = "hello there friend"
    wins = [[(0, 10, 200, "hello there", say)]]
    rb, rt, fr = S_._look_rows(wins, 10_000)
    assert len(rt) == len("hellothere") and set(rb.tolist()) == {0}
    assert rt[0] == 10 + LAT and rt[1] == 10 + LAT + S
    assert fr[0].item() == pytest.approx(0.5 / len(say)) and fr[-1].item() == pytest.approx((6 + 4 + 0.5) / len(say))
    assert len(S_._look_rows(wins, 10 + LAT + 2 * S)[1]) == 2  # letters that fall past the end are dropped


def test_look_rows_ignore_replies_that_are_not_in_the_question():
    rb, rt, fr = S_._look_rows([[(0, 10, 200, "banana", "hello there")]], 10_000)
    assert len(rb) == len(rt) == len(fr) == 0


def test_recall_rows_point_at_the_earlier_turn_that_said_the_word(monkeypatch):
    monkeypatch.setattr(S_, "RECALL", {"asked": {"what is my dog called"}})
    wins = [[(0, 20, 40, "okay", "my dog is rex"), (100, 120, 200, "rex", "what is my dog called")]]
    rb, rt, sp = S_._recall_rows(wins, 10_000)
    assert len(rt) == 3 and rt.tolist() == [120 + LAT + i * S for i in range(3)]
    assert all(0 <= v <= 20 for v in sp.tolist()) and sp[0] < sp[-1]
    rb2, rt2, _ = S_._recall_rows([[(100, 120, 200, "rex", "something else")]], 10_000)
    assert len(rt2) == 0


def test_gpu_stats_reports_nvidia_smi_or_says_it_is_missing(monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout="55, 1800 MHz\n", stderr=""))
    assert S_._gpu_stats().startswith("55, 1800 MHz | process CPU")

    def fail(*a, **k):
        raise FileNotFoundError

    monkeypatch.setattr(subprocess, "run", fail)
    assert S_._gpu_stats().startswith("nvidia-smi unavailable")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 1, stdout="", stderr="no"))
    assert S_._gpu_stats().startswith("nvidia-smi unavailable")


# ---- recordings: banks, splicing, word school, picking ---------------------------------------------------------------------------
def test_join_words_makes_one_utterance_from_recordings():
    bank = mel_bank(["say", "dog"])
    torch.manual_seed(0)
    mel = S_.join_words(random.Random(1), SIL, bank, ["say", "dog"])
    assert mel.shape[1] == 40 and mel.shape[0] >= 4 + 1 + 4
    S_.STRIDE = 2
    half = S_.join_words(random.Random(1), SIL, bank, ["say", "dog"])
    assert half.shape[0] < mel.shape[0]


def test_splice_item_builds_a_sentence_or_none_when_a_word_is_missing():
    S_.SPLICE = {"pool": [("x", "say the dog", "yes")], "bank": mel_bank(["say", "the", "dog"]), "p": 1.0}
    mel, reply, say = S_.splice_item(random.Random(1), SIL)
    assert reply == "yes" and say == "say the dog" and mel.shape[1] == 40
    S_.SPLICE = {"pool": [("x", "say cat", "yes")], "bank": mel_bank(["say"]), "p": 1.0}
    assert S_.splice_item(random.Random(1), SIL) is None
    S_.SPLICE = {"pool": [("x", "?!", "yes")], "bank": {}, "p": 1.0}
    assert S_.splice_item(random.Random(1), SIL) is None
    S_.SPLICE = {"pool": [("x", "say dog", "yes")], "bank": mel_bank(["say", "dog"]), "p": 1.0}
    S_.STRIDE = 2
    assert S_.splice_item(random.Random(1), SIL)[0].shape[0] > 0


def make_word_file(tmp_path, tags=("a", "b")):
    mels, meta = [], []
    for w in ("dog", "cat"):
        for tag in tags:
            m = torch.zeros(20, 40)
            m[6:14] = 5.0  # the word itself, silence either side
            mels.append(m)
            meta.append({"tag": tag, "prompt": w, "reply": w})
    path = tmp_path / "words.pt"
    torch.save({"mels": mels, "meta": meta}, path)
    return path


ST = {"mean": torch.zeros(40), "std": torch.ones(40)}


def test_trim_bank_cuts_silence_off_both_ends_and_filters_tags(tmp_path):
    bank = S_.trim_bank(make_word_file(tmp_path), ST, torch.zeros(40), ("a",))
    assert sorted(bank) == ["cat", "dog"] and all(len(v) == 1 for v in bank.values())
    assert bank["dog"][0].shape[0] == 8 + 2 and bank["dog"][0].mean() > 3  # one frame of margin each side
    flat = tmp_path / "flat.pt"
    torch.save({"mels": [torch.zeros(10, 40)], "meta": [{"tag": "a", "prompt": "x", "reply": "x"}]}, flat)
    assert S_.trim_bank(flat, ST, torch.zeros(40), ("a",)) == {}


def test_natural_bank_normalises_and_pools_by_reply(tmp_path):
    path = make_word_file(tmp_path)
    bank = S_.natural_bank(path, {"mean": torch.ones(40), "std": torch.full((40,), 2.0)}, ("a", "b"), 2)
    assert sorted(bank) == ["cat", "dog"] and len(bank["dog"]) == 2 and bank["dog"][0].shape[0] == 10
    assert bank["dog"][0][0, 0].item() == pytest.approx(-0.5)
    assert S_.natural_bank(path, ST, ("zzz",), 1) == {}


def echo_setup():
    words = ["dog", "cat", "cow"]
    bank = mel_bank(["say", *words])
    S_.ECHO = {"words": words, "bank": bank, "test": mel_bank(["say", *words]), "p": 1.0, "n": 3, "nat": {"dog": [torch.ones(5, 40)]}, "nat_p": 1.0, "nat_test": {"dog": [torch.ones(5, 40)], "cat": [torch.ones(6, 40)]}}
    return bank


def test_echo_item_says_back_what_it_heard():
    bank = echo_setup()
    mel, reply, say = S_.echo_item(random.Random(1), SIL, bank, 3, n=2)
    assert say == "say " + reply and len(reply.split()) == 2 and mel.shape[1] == 40
    sizes = {len(S_.echo_item(random.Random(s), SIL, S_.ECHO["test"], 3)[1].split()) for s in range(60)}
    assert sizes == {1, 2, 3}
    assert {len(S_.echo_item(random.Random(s), SIL, S_.ECHO["test"], 1)[1].split()) for s in range(10)} == {1}
    assert {len(S_.echo_item(random.Random(s), SIL, S_.ECHO["test"], 2)[1].split()) for s in range(60)} == {1, 2}


def test_echo_item_prefers_the_natural_phrase_in_training_only():
    echo_setup()
    seen = set()
    for s in range(40):
        mel, reply, say = S_.echo_item(random.Random(s), SIL, S_.ECHO["bank"], 1, n=1)
        if reply == "dog":
            seen.add(mel.shape[0])
    assert seen == {5}  # natural phrase (5 frames) every time for "dog"
    assert S_.echo_item(random.Random(0), SIL, S_.ECHO["test"], 1, n=1)[0].shape[0] > 5  # a held-out rendering is joined from words, not the natural phrase


def test_echo_testset_is_the_same_every_time_and_natural_testset_too():
    echo_setup()
    a = S_.echo_testset(SIL, n1=4, n2=3)
    b = S_.echo_testset(SIL, n1=4, n2=3)
    assert [x[1:] for x in a] == [x[1:] for x in b] and len(a) == 7
    assert [len(x[1].split()) for x in a] == [1] * 4 + [2] * 3
    nat = S_.natural_testset(n=10)
    assert len(nat) == 10 and all(x[2] == "say " + x[1] and x[1] in ("dog", "cat") for x in nat)
    assert nat == S_.natural_testset(n=10)


def test_pick_item_cue_gap_sentence_and_the_right_word():
    cue = mel_bank(["last", "number"])
    it = (torch.ones(12, 40), "-", "i saw three red cars today")
    mel, reply, say = S_.pick_item(random.Random(1), SIL, it, cue, task="last")
    assert (reply, say) == ("today", "last i saw three red cars today")
    mel, reply, say = S_.pick_item(random.Random(1), SIL, it, cue, task="number")
    assert (reply, say.split()[0]) == ("three", "number")
    assert mel.shape[0] > 12 and mel.shape[1] == 40
    assert S_.pick_item(random.Random(1), SIL, (torch.ones(3, 40), "-", "no digits here"), cue, task="number") is None
    assert S_.pick_item(random.Random(1), SIL, (torch.ones(3, 40), "-", ""), cue) is None
    kinds = {S_.pick_item(random.Random(s), SIL, it, cue)[2].split()[0] for s in range(30)}
    assert kinds == {"last", "number"}
    assert S_.pick_item(random.Random(1), SIL, (torch.ones(3, 40), "-", "plain words"), cue)[2].startswith("last")


def test_pick_testset_skips_sentences_that_cannot_be_asked():
    S_.PICK = {"cue": mel_bank(["last", "number"]), "test": mel_bank(["last", "number"]), "p": 1.0}
    its = [(torch.ones(5, 40), "-", "one two"), (torch.ones(5, 40), "-", "none here")]
    out = S_.pick_testset(SIL, its, "number")
    assert [x[1] for x in out] == ["one"]
    assert len(S_.pick_testset(SIL, its, "last")) == 2


def test_make_stream_draws_from_the_exercises_when_they_are_switched_on():
    echo_setup()
    S_.PICK = {"cue": mel_bank(["last", "number"]), "test": {}, "p": 1.0}
    _, _, _, wins = S_.make_stream(ITEMS, SIL, 1, random.Random(0))
    assert wins[0][4].split()[0] in ("last", "number")
    S_.PICK = None
    _, _, _, wins = S_.make_stream(ITEMS, SIL, 1, random.Random(0))
    assert wins[0][4].startswith("say ")
    S_.ECHO = None
    S_.SPLICE = {"pool": [("x", "say dog", "yes")], "bank": mel_bank(["say", "dog"]), "p": 1.0}
    _, _, _, wins = S_.make_stream(ITEMS, SIL, 1, random.Random(0))
    assert wins[0][4] == "say dog"


# ---- loading ------------------------------------------------------------------------------------------------------------------------
def make_data_file(tmp_path):
    mels = [torch.full((10, 40), 3.0), torch.full((9, 40), 5.0), torch.full((8, 40), 7.0)]
    meta = [{"tag": "v0", "prompt": "Hello,  World!", "reply": "hi"}, {"tag": "v0", "prompt": "What is 2+3?", "reply": "five"}, {"tag": "other", "prompt": "skip me", "reply": "x"}]
    path = tmp_path / "data.pt"
    torch.save({"mels": mels, "meta": meta, "stats": {"mean": torch.full((40,), 1.0), "std": torch.full((40,), 2.0)}}, path)
    return path


def test_load_items_normalises_cleans_the_prompt_and_filters_tags(tmp_path):
    its, st = S_.load_items(make_data_file(tmp_path), ["v0"])
    assert [(x[1], x[2]) for x in its] == [("hi", "hello world"), ("five", "what is")]
    assert its[0][0][0, 0].item() == pytest.approx(1.0) and set(st) == {"mean", "std"}
    pooled, _ = S_.load_items(make_data_file(tmp_path), ["v0"], stride=2)
    assert pooled[0][0].shape[0] == 5 and pooled[1][0].shape[0] == 5


def test_load_items_applies_the_cot_map(tmp_path, monkeypatch):
    monkeypatch.setattr(S_, "COT_MAP", {"hello world": "mapped reply"})
    its, _ = S_.load_items(make_data_file(tmp_path), ["v0"])
    assert its[0][1] == "mapped reply" and its[1][1] == "five"


def test_load_items_norm_uses_the_main_statistics(tmp_path):
    st = {"mean": torch.zeros(40), "std": torch.full((40,), 3.0)}
    its = S_.load_items_norm(make_data_file(tmp_path), ["v0"], 1, st)
    assert len(its) == 2 and its[0][0][0, 0].item() == pytest.approx(1.0)
    assert S_.load_items_norm(make_data_file(tmp_path), ["v0"], 2, st)[0][0].shape[0] == 5


# ---- recipes -------------------------------------------------------------------------------------------------------------------------
def test_load_recipe_runs_a_checked_python_file(tmp_path):
    p = tmp_path / "r.py"
    p.write_text("import math\nPARAMS = {'lr': 1e-3, 'first_w': math.floor(2.5)}\ndef lr_mult(frac): return max(0.1, 1 - frac)\n", encoding="utf-8")
    ns = S_.load_recipe(str(p))
    assert ns["PARAMS"] == {"lr": 1e-3, "first_w": 2} and ns["lr_mult"](0.25) == 0.75


@pytest.mark.parametrize(
    "src",
    ["import os\n", "from subprocess import run\n", "x = open('f')\n", "y = ().__class__\n", "import torch\nz = torch.save\n", "q = eval('1')\n"],
)
def test_load_recipe_refuses_file_and_system_access(tmp_path, src):
    p = tmp_path / "bad.py"
    p.write_text(src, encoding="utf-8")
    with pytest.raises(ValueError, match="recipe"):
        S_.load_recipe(str(p))


# ---- growing a trained brain ---------------------------------------------------------------------------------------------------------------
def test_grow_motor_keeps_the_old_function_and_new_units_write_nothing():
    H0, H1, IN = 2, 4, 3
    old = {"motor.weight_ih": torch.randn(3 * H0, IN), "motor.weight_hh": torch.randn(3 * H0, H0), "motor.bias_ih": torch.randn(3 * H0), "motor_out.weight": torch.randn(5, H0), "same": torch.ones(2)}
    own = {"motor.weight_ih": torch.zeros(3 * H1, IN), "motor.weight_hh": torch.zeros(3 * H1, H1), "motor.bias_ih": torch.zeros(3 * H1), "motor_out.weight": torch.zeros(5, H1), "same": torch.zeros(2), "extra": torch.zeros(1)}
    out = S_.grow_motor(old, own, H0, H1)
    assert "extra" not in out and torch.equal(out["same"], old["same"])
    for gate in range(3):
        assert torch.equal(out["motor.weight_ih"][gate * H1 : gate * H1 + H0], old["motor.weight_ih"][gate * H0 : (gate + 1) * H0])
        assert (out["motor.weight_hh"][gate * H1 : gate * H1 + H0, H0:] == 0).all()  # old units never read the new ones
        assert out["motor.weight_ih"][gate * H1 + H0 : (gate + 1) * H1].abs().sum() > 0  # new units can carry signal
        assert torch.equal(out["motor.bias_ih"][gate * H1 : gate * H1 + H0], old["motor.bias_ih"][gate * H0 : (gate + 1) * H0])
    assert torch.equal(out["motor_out.weight"][:, :H0], old["motor_out.weight"]) and (out["motor_out.weight"][:, H0:] == 0).all()
    assert torch.equal(S_.grow_motor(old, own, H0, H1)["motor.weight_ih"], out["motor.weight_ih"])  # deterministic


def test_grow_grid_puts_old_cells_in_the_corner_and_scales_read_outs():
    G0, G1, C = 2, 3, 2
    old = {
        "layers.0.cell": torch.ones(1, C, G0, G0, G0),
        "mouth.weight": torch.ones(5, C * G0 * G0),
        "ear.weight": torch.ones(C * G0 * G0, 4),
        "ear.bias": torch.ones(C * G0 * G0),
        "shared": torch.full((2,), 7.0),
        "aux.weight": torch.ones(3, C * G0 * G0),
    }
    own = {
        "layers.0.cell": torch.zeros(1, C, G1, G1, G1),
        "mouth.weight": torch.zeros(5, C * G1 * G1),
        "ear.weight": torch.zeros(C * G1 * G1, 4),
        "ear.bias": torch.zeros(C * G1 * G1),
        "shared": torch.zeros(2),
        "aux.weight": torch.zeros(4, C * G1 * G1),
        "new_only": torch.zeros(1),
    }
    out = S_.grow_grid(old, own, G0, G1)
    assert "new_only" not in out and "aux.weight" not in out and torch.equal(out["shared"], old["shared"])
    assert out["layers.0.cell"][:, :, :G0, :G0, :G0].eq(1).all() and out["layers.0.cell"].sum() == C * G0**3
    mouth = out["mouth.weight"].reshape(5, C, G1, G1)
    assert mouth[:, :, :G0, :G0].eq(G1 / G0).all() and mouth.sum() == pytest.approx(5 * C * G0 * G0 * G1 / G0)
    ear = out["ear.weight"].reshape(C, G1, G1, 4)
    assert ear[:, :G0, :G0].eq(1).all() and ear.sum() == C * G0 * G0 * 4
    assert out["ear.bias"].reshape(C, G1, G1)[:, :G0, :G0].eq(1).all() and out["ear.bias"].sum() == C * G0 * G0


def pipes_state(C, G, layers, with_ear=True):
    sd = {}
    for layer in range(layers):
        sd[f"layers.{layer}.cell"] = torch.randn(1, C, G, G, G)
        sd[f"layers.{layer}.pipes.0.weight"] = torch.randn(C, 1, 1)
        sd[f"layers.{layer}.pipes.0.bias"] = torch.randn(C)
        sd[f"layers.{layer}.pipes.1.weight"] = torch.randn(2 * C, C, 1)
        sd[f"layers.{layer}.pipes.1.bias"] = torch.randn(2 * C)
    sd["ear.weight"] = torch.randn(C * G * G, 4)
    sd["mouth.weight"] = torch.randn(7, C * G * G)
    sd["other"] = torch.randn(3)
    return sd


def test_grow_pipes_starts_as_the_old_brain_with_new_channels_silent():
    C0, C1, G = 2, 4, 3
    old, own = pipes_state(C0, G, 1), pipes_state(C1, G, 2)
    out = S_.grow_pipes(old, own, G)
    n0 = C0 * G * G
    assert torch.equal(out["other"], old["other"])
    assert torch.equal(out["layers.0.cell"][:, :C0], old["layers.0.cell"]) and torch.equal(out["layers.0.cell"][:, C0:], own["layers.0.cell"][:, C0:])  # new channels keep their fresh tuning
    assert torch.equal(out["ear.weight"][:n0], old["ear.weight"])
    assert torch.equal(out["mouth.weight"][:, :n0], old["mouth.weight"]) and out["mouth.weight"][:, n0:].abs().sum() == 0
    assert torch.equal(out["layers.0.pipes.0.weight"][:C0], old["layers.0.pipes.0.weight"])
    w = out["layers.0.pipes.1.weight"]
    assert torch.equal(w[:C0, :C0], old["layers.0.pipes.1.weight"][:C0]) and torch.equal(w[C1 : C1 + C0, :C0], old["layers.0.pipes.1.weight"][C0:])
    assert w[:C0, C0:].abs().sum() == 0  # nothing flows from a new channel into an old one
    assert torch.equal(out["layers.0.pipes.1.bias"][:C0], old["layers.0.pipes.1.bias"][:C0]) and torch.equal(out["layers.0.pipes.1.bias"][C1 : C1 + C0], old["layers.0.pipes.1.bias"][C0:])
    assert out["layers.1.cell"].abs().sum() == 0 and out["layers.1.pipes.1.weight"].abs().sum() == 0  # an extra layer on top starts as an identity
    assert out["layers.1.pipes.1.bias"][:C1].abs().sum() == 0 and torch.equal(out["layers.1.pipes.1.bias"][C1:], own["layers.1.pipes.1.bias"][C1:])
    assert torch.equal(out["layers.1.pipes.0.weight"], own["layers.1.pipes.0.weight"])


def test_grow_pipes_same_size_copies_and_refuses_shrinking_or_unknown_pipes():
    sd = pipes_state(2, 3, 1)
    out = S_.grow_pipes(sd, pipes_state(2, 3, 1), 3)
    assert all(torch.equal(out[k], sd[k]) for k in sd)
    with pytest.raises(AssertionError, match="fewer channels"):
        S_.grow_pipes(pipes_state(4, 3, 1), pipes_state(2, 3, 1), 3)
    odd, own = pipes_state(2, 3, 1), pipes_state(4, 3, 1)
    odd["layers.0.pipes.0.weight"] = torch.randn(3, 1, 1)
    own["layers.0.pipes.0.weight"] = torch.zeros(4, 1, 1)
    with pytest.raises(ValueError, match="unexpected"):
        S_.grow_pipes(odd, own, 3)
    kept = S_.grow_pipes(pipes_state(2, 3, 1), dict(pipes_state(4, 3, 1), **{"mouth.weight": torch.zeros(9, 4 * 9)}), 3)
    assert "mouth.weight" not in kept  # a different answer list: that read-out starts afresh
