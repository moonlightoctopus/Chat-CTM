# training recipe: REPEATING ONLY (can the network learn to say back an unfamiliar word at all?): no answer / kind aids, hearing aid on
PARAMS = dict(first_w=3.0, reply_quiet=5.0, aux_w=0.0, kind_w=0.0, ctc_w=1.0, surprise_w=0.5, fb_noise=0.05, spont=0.03, lr=4e-4, quiet_w=0.2, ema=0.998, aux_span="full", splice_p=0.0)
