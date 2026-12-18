# training recipe: the current best (lap_replyquiet): classifiers through the whole reply, quiet moments inside a reply weighted like letters
PARAMS = dict(first_w=1.91407, reply_quiet=7.62951, aux_w=0.29981, kind_w=0.43114, ctc_w=0.63292, surprise_w=0.38606, fb_noise=0.05, spont=0.02754, lr=0.00181, quiet_w=0.20053, ema=0.99, aux_span='pre', splice_p=0.0)
def lr_mult(frac):
    return 0.02 + (1.0 - 0.02) * 0.5 * (1 + math.cos(math.pi * frac))

def token_weights(TG, wins, S, LATENCY, QUIET):
    w = torch.ones(TG.shape)
    for b, ws in enumerate(wins):
        for (p0, pend, rend, reply, say) in ws:
            s0 = pend + LATENCY; e0 = min(s0 + len(reply) * S + 6, TG.shape[1])
            w[b, s0:e0] *= 1.0 + len(reply) / 10.0
    return w

def augment(M, FB, TG, wins):
    g = 1.0 + 0.200 * (torch.rand(M.shape[0], 1, 1) * 2 - 1)
    return M * g + 0.020 * torch.randn(M.shape), FB
