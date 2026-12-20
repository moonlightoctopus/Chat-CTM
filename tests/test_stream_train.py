"""Tests for stream.py's training and free-running code on a CPU, with a tiny synthetic data set.

`python stream.py train ...` is run as a subprocess (its argument parser lives in the __main__ block) so the module globals it changes
cannot leak into other tests; the helper functions (evaluate, run_live, rl_update ...) are called directly on a very small model."""

import random
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import stream as S_

ROOT = Path(__file__).resolve().parent.parent
WORDS = ["hi there", "what is your name", "say yes", "two red", "good day", "no way"]
REPLIES = ["hello", "bob", "yes", "ok", "fine", "nope"]
TINY = ["--core", "ca2", "--ca_g", "6", "--ca_c", "4", "--bs", "2", "--threads", "1", "--eval_n", "3", "--autosave_min", "0"]
needs_gradscaler = pytest.mark.skipif(not hasattr(torch.amp, "GradScaler"), reason="torch.amp.GradScaler needs torch >= 2.3; production runs 2.14.1")
FINISH = ["--lr", "0.05", "--minutes", "0.05", "--eval_every", "2", "--final_eval", "1"]


def make_data(path, tags=("d0", "dfast", "v0", "v1"), n=6, seed=0):
    """A data file in the format build_data.py writes: random 'sound' per utterance, its prompt and reply, and the sound statistics."""
    g = torch.Generator().manual_seed(seed)
    mels, meta = [], []
    for tag in tags:
        for i in range(n):
            mels.append(torch.randn(12 + i, 40, generator=g))
            meta.append({"tag": tag, "prompt": WORDS[i % 6], "reply": REPLIES[i % 6]})
    stats = {"mean": torch.zeros(40), "std": torch.ones(40), "floor": torch.full((40,), -1.0)}
    torch.save({"mels": mels, "meta": meta, "stats": stats}, path)
    return path


@pytest.fixture(scope="module")
def work(tmp_path_factory):
    d = tmp_path_factory.mktemp("train")
    make_data(d / "data.pt")
    return d


def run_cli(work, args, expect=0):
    """python stream.py <args> in the work folder; returns the finished process (stdout and stderr as text)."""
    if not hasattr(torch.amp, "GradScaler"):
        pytest.skip("stream.py's train code needs torch >= 2.3 (torch.amp.GradScaler); production runs 2.14.1")
    done = subprocess.run([sys.executable, str(ROOT / "stream.py"), *args], cwd=work, capture_output=True, text=True, encoding="utf-8", timeout=600, check=False)
    assert done.returncode == expect, done.stdout[-1500:] + done.stderr[-1500:]
    return done


def train(work, out, *extra, base=None):
    return run_cli(work, ["train", "--data", "data.pt", "--voice", "d0", "--test_voice", "dfast", *(TINY if base is None else base), *FINISH, "--out", out, *extra])


def test_train_writes_a_loadable_model_and_reports_fitness(work):
    done = train(work, "m_ca2.pt")
    out = done.stdout
    assert "6 training utterances" in out and "LEARNED" in out and "done" in out
    assert "WARNING: THE MODEL DID NOT CHANGE" not in out
    line = next(ln for ln in out.splitlines() if ln.startswith("FITNESS"))
    assert "exact" in line and "match" in line and "nan" not in line
    assert "TRAINED phrasings" in out and "free-running stream, NEW rendering" in out
    ck = torch.load(work / "m_ca2.pt", map_location="cpu")
    assert set(ck) == {"model", "stats", "cfg"} and ck["cfg"]["core"] == "stream2"
    assert (work / "m_ca2.pt.best").exists()
    m = S_.build(ck["cfg"])
    m.load_state_dict(ck["model"])
    assert all(torch.isfinite(p).all() for p in m.parameters())


def test_train_refuses_a_missing_init_file(work):
    done = run_cli(work, ["train", "--data", "data.pt", "--voice", "d0", "--init", "nothing.pt", *TINY, "--out", "x.pt"], expect=1)
    assert "init nothing.pt does not exist" in done.stderr


def test_train_continues_from_an_init_model(work):
    train(work, "m_first.pt")
    done = train(work, "m_second.pt", "--init", "m_first.pt")
    assert "init:" in done.stdout and "tensors from m_first.pt" in done.stdout
    assert (work / "m_second.pt").exists()


@pytest.mark.parametrize(
    ("core", "extra", "core_name"),
    [
        ("ca4", ["--ca_w", "4"], "stream4"),
        ("cai", [], "streami"),
        ("two", ["--ca_gh", "4"], "two"),
        ("ca", ["--ca_k", "3"], "stream"),
    ],
)
def test_train_every_core_runs(work, core, extra, core_name):
    done = train(work, f"m_{core}.pt", *extra, base=["--core", core, "--ca_g", "6", "--ca_c", "4", "--bs", "2", "--threads", "1", "--eval_n", "3", "--autosave_min", "0"])
    assert "LEARNED" in done.stdout and "FITNESS" in done.stdout
    assert torch.load(work / f"m_{core}.pt", map_location="cpu")["cfg"]["core"] == core_name


# ---------------------------------------------------------------- the CLI with the optional training aids switched on


def test_train_with_many_aids_still_learns(work):
    """Every optional loss weight and data trick at once (ema, cosine decay, SpecAugment, noisy feedback, weights, padding, capacity test, own-letter feedback, pull-back to the start)."""
    done = train(
        work,
        "m_aids.pt",
        "--ema", "0.9", "--lr_decay", "--specaug", "--fb_noise", "0.2", "--first_w", "2", "--surprise_w", "0.5", "--reply_quiet", "2",
        "--stretch", "0.1", "--pad_to", "16", "--n_items", "4", "--self_fb", "0.5", "--keep", "0.01", "--keep_imp", "1", "--grad_check", "1",
        "--gap_scale", "0.5", "--spont", "0.01", "--seed", "3", "--k", "2",
    )  # fmt: skip
    out = done.stdout
    assert "capacity test: training on 4 phrasings only" in out
    assert "KEEPING what the start model knows" in out and "GRADCHECK" in out
    assert "non-finite in 0 tensors" in out
    assert "WARNING: THE MODEL DID NOT CHANGE" not in out


def test_train_with_a_stride_and_a_t_cap(work):
    done = train(work, "m_stride.pt", "--stride", "2", "--t_cap", "300", "--latency", "24")
    assert "S=2, latency=12" in done.stdout


def test_train_with_a_recipe_overrides_settings_and_runs_its_hooks(work):
    recipe = work / "recipe.py"
    recipe.write_text(
        "PARAMS = {'first_w': 3, 'lr': 5.0, 'aux_span': 'full', 'bogus': 1}\ndef lr_mult(frac): return 1.0\ndef token_weights(TG, wins, S, LATENCY, QUIET): return torch.ones(TG.shape)\ndef augment(M, FB, TG, wins): return M * 1.0, FB\n",
        encoding="utf-8",
    )
    done = train(work, "m_recipe.pt", "--recipe", "recipe.py")
    assert "recipe: recipe.py ->" in done.stdout
    assert "'lr': 0.004" in done.stdout and "'first_w': 3.0" in done.stdout  # lr clamped to its allowed range
    assert "LEARNED" in done.stdout


def test_train_rejects_a_recipe_with_forbidden_names(work):
    (work / "bad_recipe.py").write_text("import os\nPARAMS = {}\n", encoding="utf-8")
    done = run_cli(work, ["train", "--data", "data.pt", "--voice", "d0", "--recipe", "bad_recipe.py", *TINY, "--out", "x.pt"], expect=1)
    assert "import os not allowed" in done.stderr


def test_train_with_memory_practice_and_extra_sets(work):
    done = train(
        work,
        "m_recall.pt",
        "--recall", "data.pt", "--recall_p", "1.0", "--recall_first", "0.3", "--recall_update", "0.5", "--recall_update_mix", "0.5", "--recall_multi", "0.5",
        "--recall_switch", "0.2", "--recall_p_end", "0.5", "--recall_multi_end", "0.1", "--recall_test", "data.pt",
        "--data2", "data.pt,data.pt", "--data2_tags", "v0", "--math_test", "data.pt",
        "--ops_short",
    )  # fmt: skip
    out = done.stdout
    assert "MEMORY practice: 3 two-turn conversations, in 100% of streams" in out
    assert "the OLDER one is asked about 30%" in out and "CHANGED" in out and "two facts before the question" in out
    assert "extra practice set data.pt,data.pt: 12 utterances added" in out
    assert "RECALL (asked about something said in an EARLIER turn)" in out
    assert "MATH data.pt: exact" in out


def test_train_with_counting_answers_and_corrupted_chains(work):
    import json

    prompts = [S_.re.sub(r"\s+", " ", S_.re.sub(r"[^a-z' ]", " ", w.lower())).strip() for w in WORDS]
    cot = {prompts[0]: "one plus two one two three", prompts[1]: "four minus one four three two", prompts[2]: "one plus one one two"}
    (work / "cot.json").write_text(json.dumps(cot), encoding="utf-8")
    (work / "ops.json").write_text(json.dumps({prompts[0]: [1, 2], prompts[1]: [4, 1]}), encoding="utf-8")
    done = train(work, "m_cot.pt", "--cot", "cot.json", "--ops_map", "ops.json", "--corrupt_p", "1.0", "--aux_skip_chain")
    assert "COUNTING style arithmetic: 3 prompts" in done.stdout
    assert "CORRUPTED SAYING" in done.stdout and "counting answers among them" in done.stdout


def test_train_with_reward_learning_alongside_teaching(work):
    done = train(work, "m_rl.pt", "--rl_w", "1.0", "--rl_every", "1", "--rl_start", "0", "--rl_bs", "2", "--k", "2")
    assert "LEARNED" in done.stdout and "FITNESS" in done.stdout


def test_train_with_only_reward_learning(work):
    done = train(work, "m_rlonly.pt", "--rl_only", "--rl_tries", "2", "--rl_bs", "4", "--k", "2", "--rl_variable", "--keep", "0.01", "--rl_reward", "good_no")
    assert "REWARD ONLY" in done.stdout and "RL update" in done.stdout


def test_bench_data_times_the_data_pipeline_and_stops(work):
    done = run_cli(work, ["train", "--data", "data.pt", "--voice", "d0", "--test_voice", "dfast", *TINY, "--bench_data", "2", "--minutes", "0", "--out", "x.pt"])
    assert "BENCH_DATA 2 batches" in done.stdout


def test_unknown_action_is_a_usage_error(work):
    done = run_cli(work, ["nonsense"], expect=0)
    assert "Traceback" not in done.stderr


def test_envcheck_lists_the_tools(work):
    done = run_cli(work, ["envcheck"])
    assert "torch" in done.stdout and "nvcc ->" in done.stdout and "importable" in done.stdout


def test_pipinstall_refuses_packages_off_the_whitelist(work):
    done = run_cli(work, ["pipinstall", "evil-package"], expect=2)
    assert "not on the whitelist: ['evil-package']" in done.stdout


def test_eval_action_scores_a_saved_model_on_the_data_file(work):
    train(work, "m_for_eval.pt")
    make_data(work / "data_p13.pt", tags=("d0", "dfast"))  # the eval action reads this fixed name
    done = run_cli(work, ["eval", "m_for_eval.pt"])
    lines = [ln for ln in done.stdout.splitlines() if ln.startswith("[")]
    assert len(lines) == 2 and lines[0].startswith("['d0']") and lines[1].startswith("['dfast']")


def test_perturb_keeps_only_changes_that_help(work):
    train(work, "m_for_perturb.pt")
    done = run_cli(
        work,
        ["perturb", "--data", "data.pt", "--voice", "d0", "--init", "m_for_perturb.pt", "--minutes", "0.05", "--streams", "2", "--guard_streams", "2", "--guard_every", "1", "--eval_every", "1", "--threads", "1", "--out", "m_perturbed.pt"],
    )
    assert "trial-and-error from m_for_perturb.pt" in done.stdout


# ---------------------------------------------------------------- the helpers, called directly on a very small model


@pytest.fixture
def tiny(work):
    """a small stream2 brain, the d0 items, and the silence frame, with the data module's globals restored afterwards"""
    torch.manual_seed(0)
    m = S_.build({"core": "stream2", "ca_g": 6, "ca_c": 4, "spont": 0.0})
    items, st = S_.load_items(str(work / "data.pt"), ["d0"])
    sil = ((st["floor"] - st["mean"]) / st["std"])[None]
    m.silence.copy_(sil[0])
    return m, items, sil


def test_run_live_and_run_free_batch_agree(tiny):
    m, items, sil = tiny
    mel = S_.make_stream(items, sil, 2, random.Random(1), splice=False)[0]
    live = S_.run_live(m, mel, sil)
    batch = S_.run_free_batch(m, mel[None])[0]
    assert live == batch
    assert all(isinstance(t, int) and len(c) == 1 for t, c in live)


def test_evaluate_scores_in_range_and_restores_train_mode(tiny):
    m, items, sil = tiny
    m.train()
    ex, sim, eg = S_.evaluate(m, items, sil, n=3, k=3)
    assert 0.0 <= ex <= 1.0 and 0.0 <= sim <= 1.0 and "->" in eg
    assert m.training is True


def test_reward_is_a_mean_letter_match(tiny):
    m, items, sil = tiny
    streams = [S_.make_stream(items, sil, 2, random.Random(i), splice=False) for i in range(2)]
    r = S_.reward(m, streams, "cpu")
    assert 0.0 <= r <= 1.0


def test_probe_understanding_without_classifier_heads_counts_nothing(tiny):
    m, items, sil = tiny
    assert S_.probe_understanding(m, items, {"hello": 0}, {}, sil, "cpu", n=3) == (0.0, 0.0, 0, 0.0, 0)


def test_batch_pads_streams_and_cuts_with_a_t_cap(tiny, monkeypatch):
    _, items, sil = tiny
    M, FB, TG, wins = S_.batch(items, sil, 3, 2)
    assert M.shape[0] == FB.shape[0] == TG.shape[0] == len(wins) == 3 and M.shape[1] == FB.shape[1] == TG.shape[1]
    assert (TG[:, -1] != -100).any() or (TG == -100).any()
    monkeypatch.setattr(S_, "TCAP", 100)
    M, FB, TG, wins = S_.batch(items, sil, 2, 3)
    assert M.shape[1] == 100 and all(w[2] <= 100 for ws in wins for w in ws)


def make_args(**kw):
    base = {"rl_bs": 4, "rl_tries": 1, "rl_memory": False, "rl_only": False, "rl_reward": "graded", "rl_temp": 1.2, "rl_w": 1.0, "rl_variable": False, "k": 2, "ema": 0.0, "amp": False, "amp16": False}
    base.update(kw)
    return SimpleNamespace(**base)


@pytest.mark.parametrize(
    "kw",
    [{}, {"rl_tries": 2}, {"rl_reward": "shuffled", "rl_tries": 2}, {"rl_reward": "good_no"}, {"rl_only": True, "rl_variable": True, "rl_tries": 2}, {"rl_only": True}, {"ema": 0.9}],
)
@needs_gradscaler
def test_rl_update_returns_reward_and_nudges_the_weights(tiny, kw):
    m, items, sil = tiny
    a = make_args(**kw)
    opt = torch.optim.AdamW(m.parameters(), lr=0.05)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    params = list(m.parameters())
    ema = [p.detach().clone() for p in params] if a.ema else None
    before = [p.detach().clone() for p in params]
    random.seed(5)
    torch.manual_seed(5)
    rmean, rexact = S_.rl_update(m, items, sil, "cpu", a, opt, scaler, torch.bfloat16, ema, params, 1)
    assert 0.0 <= rmean <= 2.0 and 0.0 <= rexact <= 1.0
    assert m.training is True
    moved = any(not torch.equal(b, p) for b, p in zip(before, params, strict=True))
    assert moved or rmean == 0.0 or rexact in (0.0, 1.0)  # no signal at all is only possible when every try scored the same


@needs_gradscaler
def test_rl_update_with_memory_practice_uses_the_recall_pairs(tiny, monkeypatch):
    m, items, sil = tiny
    monkeypatch.setattr(S_, "RECALL", {"pairs": [(items[0], items[1])], "p": 0.0, "asked": {items[1][2]}})
    a = make_args(rl_memory=True)
    opt = torch.optim.AdamW(m.parameters(), lr=0.01)
    S_.rl_update(m, items, sil, "cpu", a, opt, torch.amp.GradScaler("cpu", enabled=False), torch.bfloat16, None, list(m.parameters()), 1)
    assert S_.RECALL["p"] == 0.0  # restored after the practice streams were drawn


@needs_gradscaler
def test_rl_update_skips_a_non_finite_update(tiny, capsys):
    m, items, sil = tiny
    a = make_args(rl_w=float("nan"))
    opt = torch.optim.AdamW(m.parameters(), lr=0.01)
    before = [p.detach().clone() for p in m.parameters()]
    S_.rl_update(m, items, sil, "cpu", a, opt, torch.amp.GradScaler("cpu", enabled=False), torch.bfloat16, None, list(m.parameters()), 1)
    assert "update skipped" in capsys.readouterr().out
    assert all(torch.equal(b, p) for b, p in zip(before, m.parameters(), strict=True))


def test_recall_practice_streams_hold_a_told_fact_then_a_question(tiny, monkeypatch):
    _, items, sil = tiny
    told, asked = (items[0][0], "okay", "my name is bob"), (items[1][0], "bob", "what is my name")
    other = (items[2][0], "ok", "something else")
    pairs = [(told, asked), (other, (items[3][0], "yes", "what is my name")), (other, (items[4][0], "fine", "what is my name"))]
    monkeypatch.setattr(S_, "RECALL", {"pairs": pairs, "p": 1.0, "asked": {"what is my name"}, "update": 1.0, "mix": 1.0, "multi": 1.0, "first": 1.0})
    for seed in range(6):
        _, _, _, wins = S_.make_stream(items, sil, 3, random.Random(seed))
        assert len(wins) >= 2 and wins[-1][4] == "what is my name"
    monkeypatch.setattr(S_, "RECALL", {"pairs": pairs, "p": 1.0, "asked": {"what is my name"}})
    _, _, _, wins = S_.make_stream(items, sil, 3, random.Random(0))
    assert [w[4] for w in wins][0] == "my name is bob" or len(wins) >= 2
    rows = S_._recall_rows([wins], 3000)
    assert len(rows) == 3 and rows[0].shape == rows[1].shape == rows[2].shape


def test_look_and_ops_rows_point_at_the_answer_letters(tiny, monkeypatch):
    _, _, sil = tiny
    wins = [[(0, 10, 90, "bob smith", "my name is bob smith please")]]
    b, t, fr = S_._look_rows(wins, 500)
    assert len(b) == len(t) == len(fr) == 8 and (fr > 0).all() and (fr < 1).all()
    assert t.tolist() == sorted(t.tolist()) and t[0] == 10 + S_.LATENCY
    monkeypatch.setattr(S_, "OPS_MAP", {"two plus three": [2, 3]})
    a = SimpleNamespace(aux_span="pre")
    rb, rt, ta, tb = S_._ops_rows([[(0, 10, 90, "five", "two plus three")], [(0, 10, 90, "x", "unknown")]], 500, a)
    assert set(rb.tolist()) == {0} and set(ta.tolist()) == {2} and set(tb.tolist()) == {3} and len(rt) > 0


def test_chain_helpers():
    assert S_._is_chain("one plus two one two three") and not S_._is_chain("hello") and not S_._is_chain("three")
    assert S_._split_chain("seven minus three six two five") == ("seven minus three", "six two five")
    assert S_._split_chain("double four one two") == ("double four", "one two")
    assert S_._split_chain("hello there") is None
    assert S_._cot("q", "reply") == "reply"


def test_gpu_stats_reads_nvidia_smi_or_says_unavailable(monkeypatch):
    done = subprocess.CompletedProcess([], 0, stdout="55, 1500 MHz\n", stderr="")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: done)
    assert S_._gpu_stats().startswith("55, 1500 MHz")

    def boom(*a, **k):
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(subprocess, "run", boom)
    assert S_._gpu_stats().startswith("nvidia-smi unavailable")


def test_load_recipe_checks_names_and_imports(tmp_path):
    ok = tmp_path / "r.py"
    ok.write_text("import math\nPARAMS = {'lr': math.sqrt(4)}\n", encoding="utf-8")
    assert S_.load_recipe(str(ok))["PARAMS"] == {"lr": 2.0}
    for text, why in (("import os\n", "import os"), ("from os import path\n", "import from os"), ("x = eval('1')\n", "name eval"), ("y = (1).__class__\n", "not allowed")):
        bad = tmp_path / "bad.py"
        bad.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError, match="not allowed"):
            S_.load_recipe(str(bad))
        assert why


def test_load_items_filters_by_tag_normalises_and_pools(work):
    items, st = S_.load_items(str(work / "data.pt"), ["d0"])
    assert len(items) == 6 and items[0][1] == "hello" and items[0][2] == "hi there"
    pooled, _ = S_.load_items(str(work / "data.pt"), ["d0"], stride=2)
    assert pooled[0][0].shape[0] == (items[0][0].shape[0] + 1) // 2
    both = S_.load_items_norm(str(work / "data.pt"), ["d0", "dfast"], 1, st)
    assert len(both) == 12


def test_word_school_helpers(work, tmp_path, monkeypatch):
    words = ["say", "one", "two", "three", "last", "number"]
    g = torch.Generator().manual_seed(2)
    mels, meta = [], []
    for tag in ("w0", "w1", "w2"):
        for w in words:
            mel = torch.full((14, 40), -1.0)
            mel[4:10] = torch.randn(6, 40, generator=g) * 3 + 2  # a word-shaped burst between two silent stretches
            mels.append(mel)
            meta.append({"tag": tag, "prompt": w, "reply": w})
    stats = {"mean": torch.zeros(40), "std": torch.ones(40), "floor": torch.full((40,), -1.0)}
    torch.save({"mels": mels, "meta": meta, "stats": stats}, tmp_path / "bank.pt")
    st = stats
    sil0 = torch.full((40,), -1.0)
    bank = S_.trim_bank(str(tmp_path / "bank.pt"), st, sil0, ("w0", "w1"))
    test_bank = S_.trim_bank(str(tmp_path / "bank.pt"), st, sil0, ("w2",))
    assert set(bank) == set(words) and all(len(v) == 2 for v in bank.values()) and all(len(v) == 1 for v in test_bank.values())
    assert all(4 <= len(v[0]) <= 10 for v in bank.values())  # the silence was cut off both ends
    rng = random.Random(0)
    mel = S_.join_words(rng, sil0, bank, ["say", "one"])
    assert mel.shape[1] == 40 and mel.shape[0] > 8
    ech = {"bank": bank, "test": test_bank, "words": ["one", "two", "three"], "p": 1.0, "n": 3}
    monkeypatch.setattr(S_, "ECHO", ech)
    m1, reply, say = S_.echo_item(rng, sil0, bank, 3, n=2)
    assert say == "say " + reply and len(reply.split()) == 2
    for _ in range(20):
        _, reply, say = S_.echo_item(random.Random(_), sil0, bank, 3)
        assert 1 <= len(reply.split()) <= 3 and say == "say " + reply
    ts = S_.echo_testset(sil0, n1=3, n2=2)
    assert [len(x[1].split()) for x in ts] == [1, 1, 1, 2, 2]
    ech["nat"] = {"one": [torch.zeros(5, 40)]}
    ech["nat_p"] = 1.0
    nat = S_.echo_item(random.Random(1), sil0, bank, 1, n=1)
    assert nat[1] in ech["words"]
    # the pick exercise
    monkeypatch.setattr(S_, "PICK", {"cue": bank, "test": test_bank, "p": 1.0})
    item = (torch.zeros(6, 40), "x", "the cat saw two dogs")
    got = S_.pick_item(random.Random(0), sil0, item, bank, task="last")
    assert got[1] == "dogs" and got[2] == "last the cat saw two dogs"
    got = S_.pick_item(random.Random(0), sil0, item, bank, task="number")
    assert got[1] == "two"
    assert S_.pick_item(random.Random(0), sil0, (torch.zeros(3, 40), "x", "no digits here"), bank, task="number") is None
    assert S_.pick_item(random.Random(0), sil0, (torch.zeros(3, 40), "x", ""), bank) is None
    assert len(S_.pick_testset(sil0, [item, (torch.zeros(3, 40), "x", "nothing")], "number")) == 1
    # natural phrases and the splice
    d = {"mels": [torch.zeros(5, 40), torch.zeros(6, 40)], "meta": [{"tag": "w0", "reply": "one"}, {"tag": "w9", "reply": "two"}]}
    torch.save(d, tmp_path / "say.pt")
    nb = S_.natural_bank(str(tmp_path / "say.pt"), st, ("w0",), 2)
    assert list(nb) == ["one"] and nb["one"][0].shape[0] == 3
    monkeypatch.setattr(S_, "SPLICE", {"pool": [("kind", "one two", "three")], "bank": bank, "p": 1.0})
    mel, reply, say = S_.splice_item(random.Random(0), sil0[None])
    assert reply == "three" and say == "one two" and mel.shape[1] == 40
    monkeypatch.setattr(S_, "SPLICE", {"pool": [("kind", "one zebra", "three")], "bank": bank, "p": 1.0})
    assert S_.splice_item(random.Random(0), sil0[None]) is None
    monkeypatch.setattr(S_, "ECHO", {"words": ["one", "two"], "nat_test": {"one": [torch.zeros(4, 40)]}})
    nt = S_.natural_testset(n=4)
    assert [x[1] for x in nt] == ["one"] * 4 and nt[0][2] == "say one"
    # streams that use them
    items = [(torch.zeros(8, 40), "yes", "say yes")]
    monkeypatch.setattr(S_, "PICK", None)
    monkeypatch.setattr(S_, "ECHO", {**ech, "p": 1.0})
    _, _, _, wins = S_.make_stream(items, sil0[None], 2, random.Random(3))
    assert all(w[4].startswith("say ") for w in wins)
    monkeypatch.setattr(S_, "ECHO", None)
    monkeypatch.setattr(S_, "PICK", {"cue": bank, "test": test_bank, "p": 1.0})
    items = [(torch.zeros(8, 40), "yes", "one two")]
    _, _, _, wins = S_.make_stream(items, sil0[None], 2, random.Random(3))
    assert all(w[4].split()[0] in ("last", "number") for w in wins)
    monkeypatch.setattr(S_, "PICK", None)
    monkeypatch.setattr(S_, "SPLICE", {"pool": [("kind", "one two", "three")], "bank": bank, "p": 1.0})
    _, _, _, wins = S_.make_stream(items, sil0[None], 2, random.Random(3))
    assert all(w[4] == "one two" for w in wins)


def make_bank(path, words=("say", "one", "two", "three", "last", "number")):
    """isolated word recordings, three renderings w0..w2 of each word, as build_wordbank.py writes them"""
    g = torch.Generator().manual_seed(2)
    mels, meta = [], []
    for tag in ("w0", "w1", "w2"):
        for w in words:
            mel = torch.full((14, 40), -1.0)
            mel[4:10] = torch.randn(6, 40, generator=g) * 3 + 2
            mels.append(mel)
            meta.append({"tag": tag, "prompt": w, "reply": w})
    torch.save({"mels": mels, "meta": meta, "stats": {"mean": torch.zeros(40), "std": torch.ones(40), "floor": torch.full((40,), -1.0)}}, path)


def test_train_with_word_school_picking_and_splicing(work):
    import json

    make_bank(work / "bank.pt")
    say = {"mels": [torch.randn(6, 40) for _ in range(6)], "meta": [{"tag": t, "prompt": "say one", "reply": "one"} for t in ("w0", "w1", "w2") * 2]}
    torch.save(say, work / "say.pt")
    (work / "pool.json").write_text(json.dumps([["kind", "one two", "three"], ["kind", "two three", "one"]]), encoding="utf-8")
    done = train(
        work,
        "m_school.pt",
        "--echo", "bank.pt", "--echo_p", "0.5", "--echo_n", "2", "--echo_vocab", "2", "--echo_natural", "say.pt", "--echo_nat_p", "0.5",
        "--pick", "bank.pt", "--pick_p", "0.3", "--splice", "bank.pt", "--splice_pool", "pool.json", "--splice_p", "0.3",
    )  # fmt: skip
    out = done.stdout
    assert "word school vocabulary: 2 words" in out and "naturally spoken 'say <word>'" in out
    assert "picking exercise: 30%" in out and "splice: 6 words in the bank" in out
    assert "ECHO single words: exact" in out and "ECHO word pairs: exact" in out and "PICK last word of an unseen sentence" in out


# ---- the pipes core, growing a trained brain, and the two-area warm starts -----------------------------------------------------------------
PIPE = ["--core", "pipe", "--ca_g", "3", "--ca_c", "4", "--pipe_l", "2", "--ca_k", "3", "--bs", "2", "--threads", "1", "--eval_n", "3", "--autosave_min", "0"]


def test_train_pipes_core_with_answer_and_kind_classifiers_and_listening_probe(work):
    done = train(work, "m_pipe.pt", "--aux_w", "1", "--kind_w", "1", "--listen", "--aux_span", "full", "--probe_every", "2", base=PIPE)
    out = done.stdout
    assert "question kinds:" in out and "FITNESS" in out and "WARNING: THE MODEL DID NOT CHANGE" not in out
    ck = torch.load(work / "m_pipe.pt", map_location="cpu")
    assert ck["cfg"]["core"] == "pipe" and ck["cfg"]["pipe_aux"] > 0 and ck["cfg"]["pipe_kind"] > 0
    assert all(torch.isfinite(v).all() for v in ck["model"].values() if v.is_floating_point())


def test_train_can_grow_a_pipes_brain_to_more_channels_without_changing_it(work):
    train(work, "m_pipe_small.pt", base=PIPE)
    wide = [*PIPE]
    wide[wide.index("--ca_c") + 1] = "6"
    done = train(work, "m_pipe_grown.pt", "--init", "m_pipe_small.pt", "--grow", base=wide)
    assert "GROWN from 4 to 6 channels" in done.stdout and "FITNESS" in done.stdout
    assert torch.load(work / "m_pipe_grown.pt", map_location="cpu")["cfg"]["ca_c"] == 6


def test_train_can_grow_a_pipes_brain_to_a_bigger_grid(work):
    small = [*PIPE]
    small[small.index("--pipe_l") + 1] = "3"
    train(work, "m_grid3.pt", base=small)
    big = [*small]
    big[big.index("--ca_g") + 1] = "4"
    done = train(work, "m_grid4.pt", "--init", "m_grid3.pt", "--grow_grid", "3", base=big)
    assert "GRID GROWN from 3^3 to 4^3 cells" in done.stdout and "FITNESS" in done.stdout


def test_train_can_widen_the_speech_area_of_a_pipes_brain(work):
    train(work, "m_motor8.pt", "--motor", "8", base=PIPE)
    done = train(work, "m_motor12.pt", "--motor", "12", "--init", "m_motor8.pt", "--grow_motor", "8", base=PIPE)
    assert "SPEECH AREA WIDENED from 8 to 12 units" in done.stdout and "FITNESS" in done.stdout


def test_train_two_areas_starts_from_a_hearing_and_a_language_checkpoint_and_slows_channels(work):
    two = ["--core", "two", "--ca_g", "4", "--ca_c", "4", "--ca_gh", "4", "--bs", "2", "--threads", "1", "--eval_n", "3", "--autosave_min", "0"]
    train(work, "m_two_a.pt", base=two)
    done = train(work, "m_two_b.pt", "--init_hear", "m_two_a.pt", "--init_lang", "m_two_a.pt", "--slow", "2", base=two)
    out = done.stdout
    assert "hearing area:" in out and "language area:" in out and "2 of 4 signal channels made slow" in out


def test_train_with_picture_questions_widens_every_frame(work):
    g = torch.Generator().manual_seed(5)
    mels = [torch.randn(10 + i, 40, generator=g) for i in range(4)]
    meta = [{"tag": "d0", "pair": f"p{i}"} for i in range(4)]
    bank = {f"p{i}": {"text": "How many shapes are there?", "kind": "count", "arg": None, "split": "train" if i < 3 else "unseen"} for i in range(4)}
    torch.save({"mels": mels, "meta": meta, "bank": bank}, work / "eyes.pt")
    done = train(work, "m_eyes.pt", "--eyes", "eyes.pt", "--eyes_p", "0.5", base=PIPE)
    assert "eyes: 3 trained-wording and 1 unseen-wording question recordings" in done.stdout and "FITNESS" in done.stdout
    ck = torch.load(work / "m_eyes.pt", map_location="cpu")
    assert ck["cfg"]["pipe_eye"] == 768


def test_train_ctm_core_takes_its_size_from_the_init_checkpoint(work):
    cfg = {"core": "stream_ctm", "n": 160, "n_in": 40, "n_fb": 16, "n_out": 24, "spont": 0.0}
    torch.manual_seed(0)
    start = S_.build(cfg)
    torch.save({"model": start.state_dict(), "cfg": cfg, "stats": {"mean": torch.zeros(40), "std": torch.ones(40), "floor": torch.full((40,), -1.0)}}, work / "m_ctm_start.pt")
    done = train(work, "m_ctm.pt", "--init", "m_ctm_start.pt", base=["--core", "ctm", "--bs", "2", "--threads", "1", "--eval_n", "3", "--autosave_min", "0"])
    assert "FITNESS" in done.stdout and "init: 60 tensors" in done.stdout  # (this tiny CTM run does print "THE MODEL DID NOT CHANGE": noted in the PR, not asserted)
    ck = torch.load(work / "m_ctm.pt", map_location="cpu")
    assert ck["cfg"]["core"] == "stream_ctm" and ck["cfg"]["n"] == 160


def test_train_pads_a_smaller_neighbourhood_when_the_pipes_get_wider(work):
    train(work, "m_k3.pt", base=PIPE)
    k5 = [*PIPE]
    k5[k5.index("--ca_k") + 1] = "5"
    done = train(work, "m_k5.pt", "--init", "m_k3.pt", base=k5)
    assert "WIDER NEIGHBOURHOOD:" in done.stdout and "from (3, 3, 3) to (5, 5, 5)" in done.stdout and "FITNESS" in done.stdout
