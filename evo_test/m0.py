# training recipe: the current best (lap_replyquiet): classifiers through the whole reply, quiet moments inside a reply weighted like letters
PARAMS = dict(first_w=3.0, reply_quiet=5.0, aux_w=0.5, kind_w=0.5, ctc_w=0.74612, surprise_w=0.5, fb_noise=0.05, spont=0.03, lr=0.001, quiet_w=0.2, ema=0.998, aux_span='pre', splice_p=0.0)

def lr_mult(frac):
    return 0.02 + (1.0 - 0.02) * 0.5 * (1 + math.cos(math.pi * frac))
