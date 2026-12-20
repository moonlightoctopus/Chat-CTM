"""The always-on brains in stream.py (CTM, 2-D / 3-D / 4-D cellular automata, inner voice, two areas) on tiny CPU sizes."""

import pytest
import torch

import stream as S_

B, T = 2, 7


def mk(kind):
    torch.manual_seed(0)
    if kind == "ctm":
        return S_.StreamCTM(n=160, n_in=40, n_fb=16, n_out=24)
    if kind == "ca4":
        return S_.StreamCA4(G=3, W=3, C=2)
    if kind == "ca2":
        return S_.StreamCA2(G=5, C=2)
    if kind == "ca":
        return S_.StreamCA(G=4, C=2, k=3)
    if kind == "ca_slow":
        return S_.StreamCA(G=4, C=2, k=3, fast=False)
    if kind == "ca_sep":
        return S_.StreamCA(G=4, C=2, k=3, sep=True)
    if kind == "ca_hex":
        return S_.StreamCA(G=5, C=2, hex=True)
    if kind == "inner":
        return S_.StreamCAInner(G=4, C=2)
    return S_.StreamTwoArea(G=4, C=2, Gh=4)


KINDS = ["ctm", "ca4", "ca2", "ca", "ca_slow", "ca_sep", "ca_hex", "inner", "two"]


def data(seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, T, 40, generator=g), torch.randint(0, 256, (B, T), generator=g)


def stepwise(m, mel, fb):
    m.begin()
    x, h = m.zero_state(B, mel)
    out = []
    for t in range(mel.shape[1]):
        x, h = m.step(x, h, mel[:, t], fb[:, t])
        out.append(m.speak_logits(x))
    return torch.stack(out, 1)


@pytest.mark.parametrize("kind", KINDS)
def test_forward_equals_stepping_one_moment_at_a_time(kind):
    m = mk(kind).eval()
    mel, fb = data()
    with torch.no_grad():
        mouth, hear = m(mel, fb, chunk=3)
        assert mouth.shape == (B, T, 257) and hear.shape == (B, T, 257)
        assert torch.isfinite(mouth).all() and torch.isfinite(hear).all()
        torch.testing.assert_close(mouth, stepwise(m, mel, fb), atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("kind", KINDS)
def test_checkpointed_chunks_give_the_same_answer_and_gradients(kind):
    m = mk(kind).train()
    mel, fb = data()
    plain = m(mel, fb, chunk=3)[0]
    plain.sum().backward()
    g1 = [p.grad.clone() for p in m.parameters() if p.grad is not None]
    m.zero_grad()
    m.ckpt = True
    chk = m(mel, fb, chunk=3)[0]
    chk.sum().backward()
    g2 = [p.grad.clone() for p in m.parameters() if p.grad is not None]
    torch.testing.assert_close(plain, chk, atol=1e-5, rtol=1e-4)
    assert g1 and len(g1) == len(g2)
    for a, b in zip(g1, g2, strict=True):
        torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-3)


def test_output_does_not_depend_on_the_chunk_size():
    m = mk("ca").eval()
    mel, fb = data()
    with torch.no_grad():
        torch.testing.assert_close(m(mel, fb, chunk=2)[0], m(mel, fb, chunk=48)[0], atol=1e-5, rtol=1e-4)


def test_fast_and_plain_loops_of_the_ca_agree():
    m = mk("ca").eval()
    mel, fb = data()
    x, h = m.zero_state(B, mel)
    with torch.no_grad():
        fast = m._run(x, h, mel, fb)
        slow = m._run_slow(x, h, mel, fb)
    for a, b in zip(fast[2:], slow[2:], strict=True):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(fast[0], slow[0], atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("kind", ["ctm", "ca4", "ca2", "ca", "ca_slow", "inner", "two"])
def test_spontaneous_firing_kicks_the_state_and_is_off_by_default(kind):
    mel, fb = data()
    calm = mk(kind)
    assert calm.spont == 0.0
    noisy = mk(kind)
    noisy.spont = 5.0
    calm.begin()
    noisy.begin()
    x0, h0 = calm.zero_state(B, mel)
    x1, h1 = noisy.zero_state(B, mel)
    torch.manual_seed(3)
    a = calm.step(x0, h0, mel[:, 0], fb[:, 0])[0]
    torch.manual_seed(3)
    b = noisy.step(x1, h1, mel[:, 0], fb[:, 0])[0]
    flat = lambda s: torch.cat([t.flatten() for t in (s if isinstance(s, tuple) else (s,))])  # noqa: E731
    assert not torch.equal(flat(a), flat(b))


def test_ca_spont_in_the_chunked_loop():
    m = mk("ca")
    m.spont = 5.0
    mel, fb = data()
    x, h = m.zero_state(B, mel)
    torch.manual_seed(0)
    noisy = m._run(x, h, mel, fb)[0]
    m.spont = 0.0
    calm = m._run(x, h, mel, fb)[0]
    assert not torch.equal(noisy, calm)


def test_inner_voice_hears_a_letter_or_nothing():
    m = mk("inner")
    mel, fb = data()
    x, tok = m.zero_state(B, mel)
    assert tok.tolist() == [S_.NONE] * B
    for t in range(3):
        x, tok = m.step(x, tok, mel[:, t], fb[:, t])
    assert tok.shape == (B,) and tok.dtype == torch.long
    assert bool(((tok == S_.NONE) | ((tok >= 0) & (tok < 256))).all())


def test_two_areas_hearing_area_never_gets_the_echo():
    m = mk("two")
    mel, fb = data()
    mel2 = mel.clone()
    s1, tok1 = m.zero_state(B, mel)
    s2, tok2 = m.zero_state(B, mel)
    (xh1, _), _ = m.step(s1, tok1, mel[:, 0], fb[:, 0])
    (xh2, _), _ = m.step(s2, tok2, mel2[:, 0], (fb[:, 0] + 1) % 256)
    torch.testing.assert_close(xh1, xh2)  # the hearing area is fed NONE as its echo whatever was said


def test_ctm_exposes_its_silence_and_edge_weights():
    m = mk("ctm")
    assert m.silence.shape[-1] >= 40
    m.begin()
    assert m._wk is not None


def test_ca4_tau_is_positive_and_above_one():
    assert bool((mk("ca4").tau() > 1.5).all()) and bool((mk("ca2").tau() > 1.5).all())


@pytest.mark.parametrize(
    ("cfg", "cls"),
    [
        ({"core": "two", "ca_g": 4, "ca_c": 2}, S_.StreamTwoArea),
        ({"core": "streami", "ca_g": 4, "ca_c": 2}, S_.StreamCAInner),
        ({"core": "stream2", "ca_g": 5, "ca_c": 2}, S_.StreamCA2),
        ({"core": "stream4", "ca_g": 3, "ca_w": 3, "ca_c": 2}, S_.StreamCA4),
        ({"core": "stream_ctm", "n": 160, "n_in": 40, "n_fb": 16, "n_out": 24}, S_.StreamCTM),
        ({"ca_g": 4, "ca_c": 2, "ca_fast": False, "ca_k": 3}, S_.StreamCA),
    ],
)
def test_build_picks_the_core_from_the_config(cfg, cls):
    m = S_.build(dict(cfg, spont=0.25))
    assert type(m) is cls and m.spont == 0.25


def test_persistent_kernel_path_matches_the_plain_loop_on_cpu():
    torch.manual_seed(0)
    m = S_.StreamCA(G=12, C=12, k=5, persist=True).eval()
    mel, fb = data()
    with torch.no_grad():
        kernel = m(mel[:1, :4], fb[:1, :4])
        m.persist = False
        plain = m(mel[:1, :4], fb[:1, :4])
    torch.testing.assert_close(kernel[0], plain[0], atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(kernel[1], plain[1], atol=1e-5, rtol=1e-4)


def test_build_makes_a_pipes_brain():
    m = S_.build({"core": "pipe", "ca_g": 3, "ca_c": 4, "pipe_l": 2, "spont": 0.0})
    mel, fb = data()
    with torch.no_grad():
        out = m(mel[:1, :4], fb[:1, :4])
    assert type(m).__name__ == "StreamPipe" and out[0].shape == (1, 4, 257)
