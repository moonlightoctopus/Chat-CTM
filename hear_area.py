"""HEARING AREA (2026-12-07): a small causal recurrent network that helps the hearing head spell what it is hearing.
It reads what the grid gives the hearing head plus the sound itself, and its letters are ADDED to the head's (zero at first: a warm-started brain behaves exactly as before)."""
import torch, torch.nn as nn, torch.nn.functional as F

KS = 5                                                                           # moments of sound seen at once (now and the 4 before: causal)
AHEAD = (3, 8)                                                                   # next-sound practice: how many moments ahead it guesses (60 and 160 ms)


class HearArea(nn.Module):
    def __init__(self, heard_dim, n_mel=40, d=128, h=384, layers=2, predict=False):
        super().__init__()
        self.pin = nn.Linear(heard_dim, d); self.snd = nn.Conv1d(n_mel, d, KS)
        self.gru = nn.GRU(2 * d, h, num_layers=layers, batch_first=True)
        self.out = nn.Linear(h, 257); nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)
        self.pred = nn.Linear(h, len(AHEAD) * n_mel) if predict else None          # NEXT-SOUND practice (BRAIN.md): guess the sound it is about to hear, as the auditory cortex does.  No labels needed.
        self.pred_loss = None

    def forward(self, heard, mel, sil):                                          # (B, T, heard_dim), (B, T, n_mel) -> (B, T, 257) to add to the head's letters
        with torch.autocast(device_type=mel.device.type, enabled=False):
            heard, mel = heard.float(), mel.float()
            s = torch.tanh(self.snd(F.pad((mel - sil).transpose(1, 2), (KS - 1, 0)))).transpose(1, 2)
            u = torch.cat([torch.tanh(self.pin(heard)), s], -1)
            g = None
            if self.training and torch.is_grad_enabled() and u.is_cuda and u.shape[1] > 8 and getattr(self, "_gg", True) is not False:   # one launch instead of thousands (gru_graph.py)
                try:
                    if not hasattr(self, "_gg"):
                        import gru_graph; self._gg = gru_graph.GraphedGRU(self.gru)
                    g = self._gg(u)
                except Exception as e:                                               # an unattended run must not die over a speed-up
                    print(f"hearing area: CUDA graph failed ({e}); using the ordinary GRU", flush=True); self._gg = False
            if g is None: g = self.gru(u)[0]
            if self.pred is not None and torch.is_grad_enabled(): self.pred_loss = self.next_sound_loss(g, mel - sil)
            return self.out(g)

    def next_sound_loss(self, g, s):                                             # g (B, T, h) state, s (B, T, n_mel) sound above silence
        """how wrong the guesses of the coming sound were, counted only where there IS sound coming (guessing silence is no practice)"""
        loud = (s.mean(-1) > 0.4).float()
        p = self.pred(g).view(g.shape[0], g.shape[1], len(AHEAD), -1)
        tot = g.new_zeros(()); n = g.new_zeros(())
        for i, k in enumerate(AHEAD):
            d = F.smooth_l1_loss(p[:, :-k, i], s[:, k:], reduction="none").mean(-1)
            tot = tot + (d * loud[:, k:]).sum(); n = n + loud[:, k:].sum()
        return tot / n.clamp(min=1.0)

    def step(self, heard, mel_t, sil, st):                                       # (B, heard_dim), (B, n_mel) one moment -> (B, 257), state
        past, h = st if st is not None else (mel_t.new_zeros(mel_t.shape[0], KS - 1, mel_t.shape[1]), None)
        win = torch.cat([past, (mel_t - sil)[:, None]], 1).float()
        s = torch.tanh(self.snd(win.transpose(1, 2)))[:, :, 0]
        g, h = self.gru(torch.cat([torch.tanh(self.pin(heard.float())), s], -1)[:, None], h)
        return self.out(g[:, 0]), (win[:, 1:], h)
