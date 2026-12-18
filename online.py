"""Learning while chatting.

After the model replies, a correction (the reply it should have given) is turned into a few quick updates of the
output stage - the synapses that turn neuron activity into letters.  Two brain-like safeguards:
  * rehearsal: every update also replays a few earlier examples (what was taught before, and what the user
    approved), so new facts do not overwrite old ones;
  * sleep(): the changes made during use are either kept (the largest ones, merged into permanent weights) or
    erased (the small ones).
(Changing the recurrent weights online was tried first; the dynamics are too sensitive for that - tiny steps broke
everything - so recurrent plasticity stays in training, where it can be introduced gradually.)"""
import os, random, tempfile
import torch
import torch.nn.functional as F
import data_pipeline as dp
from chat_synth2 import speakable
from ctm import CTM, EOS


def load(ckpt, data=None, n_legacy=256, snap=False):
    ck = torch.load(ckpt, map_location="cpu")
    if "model" in ck:
        st, cfg, sd = ck["stats"], ck["cfg"], ck["model"]
        n, k, g = cfg["n"], cfg["k_local"], cfg.get("g", 1.1)
    else:
        st, sd, n, k, g = torch.load(data)["stats"], ck, n_legacy, 32, 1.1
    cfg_ = ck.get('cfg', {}) if 'model' in ck else {}
    if cfg_.get('core') == 'ca':                                      # cellular-automaton core
        import ca
        if 'hear_head.weight' in sd:
            m = ca.CAInner(G=cfg_.get('ca_g', 12), C=cfg_.get('ca_c', 8), hex=cfg_.get('ca_hex', False), think=cfg_.get('think', 32))
        else:
            m = ca.CACore(G=cfg_.get('ca_g', 12), C=cfg_.get('ca_c', 8), hex=cfg_.get('ca_hex', False), plastic=False); m.use_inner = False
        m.load_state_dict(sd, strict=False); m.silence.copy_((st["floor"] - st["mean"]) / st["std"]); m.eval()
        m.reply_S = int(cfg_.get('S', 4)); m.echo = False
        return m, st
    m = CTM(n=n, k_local=k, g=g, plastic=False, n_in=cfg_.get('n_in', 48), n_fb=cfg_.get('n_fb', 16), n_out=cfg_.get('n_out', 64))
    m.use_mem = bool(ck.get('cfg', {}).get('mem', False)) if 'model' in ck else False
    m.use_inner = bool(ck.get('cfg', {}).get('inner', False)) if 'model' in ck else False
    m.use_copy = bool(ck.get('cfg', {}).get('copy', False)) if 'model' in ck else False
    m.echo = bool(ck.get('cfg', {}).get('echo', False)) if 'model' in ck else False
    m.think = int(ck.get('cfg', {}).get('think', 0)) if 'model' in ck else 0
    m.reply_S = int(ck.get('cfg', {}).get('S', 4)) if 'model' in ck else 4
    m.load_state_dict(sd, strict=False)
    m.silence.copy_((st["floor"] - st["mean"]) / st["std"])
    try:
        if not snap: raise RuntimeError('no lexicon: the network must recognise words on its own')
        import re, chat_synth5
        words = sorted({w for q, r in chat_synth5.synth_pairs() for w in re.findall(r"[a-z0-9']+", (q + ' ' + r).lower())})
        m.vocab, m.vocab_list = set(words), words
    except Exception: pass
    m.eval()
    for p in m.parameters(): p.requires_grad_(False)
    return m, st


def hear(text, st, backend="sapi", voice="Microsoft David Desktop", rate=0):
    tmp = tempfile.mkdtemp()
    dp.synth([dict(id="q", text=speakable(text), voice=voice, rate=rate, pitch=50)], tmp, backend)
    mel = (torch.from_numpy(dp.logmel(os.path.join(tmp, "q.wav"))) - st["mean"]) / st["std"]
    return mel[None]


def strip_echo(text):
    """The network thinks out loud: '<question as heard> = <answer>'.  Show only the answer."""
    return text.split(" = ", 1)[1].strip() if " = " in text else text


def reply(m, mel, show_thinking=False, first_sentence=True):
    with torch.no_grad():
        r = m.generate(mel, max_len=260 if getattr(m, "echo", False) else 40)
    r = r if (show_thinking or not getattr(m, "echo", False)) else strip_echo(r)
    if first_sentence and not show_thinking:                  # these replies are one short sentence; a net that does not yet know when to stop just rambles after it
        import re as _re
        r = _re.split(r"(?<=[.!?])\s", r.strip(), maxsplit=1)[0]
    return r


class Learner:
    def __init__(self, m, anchors=(), lr=0.03, max_steps=25, replay=8, lam=0.0, seed=0):
        self.m, self.lr, self.max_steps, self.replay, self.lam = m, lr, max_steps, replay, lam
        self.anchors = list(anchors)                    # (mel, reply) pairs to rehearse
        self.params = list(m.readout.parameters()); self._tx = {}
        for p in self.params: p.requires_grad_(True)
        self.base = [p.detach().clone() for p in self.params]
        self.rng = random.Random(seed)

    def _loss(self, items):
        tot = 0.0
        for mel, target in items:
            t = torch.tensor(list(target.encode("latin1")) + [EOS])[None]
            inn = None
            if getattr(self.m, "use_inner", False):
                key = id(mel)
                if key not in self._tx: self._tx[key] = torch.tensor(list(self.m.transcribe(mel)) or [32])[None]
                inn = self._tx[key]
            tot = tot + F.cross_entropy(self.m(mel, t, inner=inn)[0], t[0])
        return tot / len(items)

    def teach(self, mel, target, check=None):
        """Learn `target` as the reply to `mel` (a spoken prompt): cosine-decayed steps, replaying old examples, with an
        elastic pull back toward the weights as they were (`lam`).  Retries if the reply is still wrong."""
        import math
        rehearse = self.rng.sample(self.anchors, min(self.replay, len(self.anchors)))
        items = [(mel, target)] + rehearse
        opt = torch.optim.Adam(self.params, lr=self.lr)
        total = 0
        for rnd in range(3):
            lr0 = self.lr / (2 ** rnd)
            for s in range(1, self.max_steps + 1):
                for g in opt.param_groups: g["lr"] = lr0 * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * s / self.max_steps)))
                loss = self._loss(items)
                if self.lam: loss = loss + self.lam * sum(((p - b) ** 2).sum() for p, b in zip(self.params, self.base))
                opt.zero_grad(); loss.backward(); opt.step()
                total += 1
            if check is None or check(): break
        self.anchors.append((mel, target))
        return total

    def approve(self, mel, text):
        """The user was happy with this reply: rehearse it from now on (no update)."""
        self.anchors.append((mel, text))

    def change_size(self):
        return sum(((p.detach() - b).abs().sum().item()) for p, b in zip(self.params, self.base))

    @torch.no_grad()
    def sleep(self, keep=0.3):
        """Downtime: keep the largest `keep` fraction of the changes made during use, erase the rest."""
        kept = tot = 0
        for p, b in zip(self.params, self.base):
            dlt = p - b
            mag = dlt.abs().flatten()
            k = max(1, int(keep * mag.numel()))
            thr = mag.kthvalue(mag.numel() - k + 1).values
            mask = dlt.abs() >= thr
            p.copy_(b + dlt * mask); b.copy_(p)
            kept += int(mask.sum()); tot += mask.numel()
        return kept / tot
