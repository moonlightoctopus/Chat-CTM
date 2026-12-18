import ast
s=open('pipes.py',encoding='utf8').read()
def rep(a,b):
    global s
    assert s.count(a)==1,(a,s.count(a)); s=s.replace(a,b)
rep("spatial_every=1, n_aux=0, n_kind=0, eye_dim=0","spatial_every=1, n_aux=0, n_kind=0, motor=0, eye_dim=0")
rep('''        self.register_buffer("silence", torch.zeros(n_mel))''','''        self.motor_n = motor                                                     # SPEECH AREA: a small recurrent network between understanding and the mouth
        if motor:                                                                # (it keeps its place in the word it is saying; learned like everything else)
            self.motor_in = nn.Linear(C * G * G, 128); self.motor_fb = nn.Embedding(258, 32)
            self.motor = nn.GRU(160, motor, batch_first=True); self.motor_out = nn.Linear(motor, 257)
            nn.init.zeros_(self.motor_out.weight); nn.init.zeros_(self.motor_out.bias)    # silent at first: a warm-started brain behaves exactly as before
        self.register_buffer("silence", torch.zeros(n_mel))''')
rep('''        feats = torch.cat(O, 1); outs = (self.mouth(feats), self.hear_head(torch.cat(Hs, 1)))''','''        feats = torch.cat(O, 1); said = self.mouth(feats)
        if self.motor_n: said = said + self._speech(feats, fb, None)[0]
        outs = (said, self.hear_head(torch.cat(Hs, 1)))''')
rep('''    # ---- live: moment by moment (identical equations) ----''','''    def _speech(self, feats, fb, mh):                                            # (B, T, features), (B, T) own letters, memory -> (what to add to the mouth, memory)
        inp = torch.cat([torch.tanh(self.motor_in(feats)), self.motor_fb(fb)], -1)
        with torch.autocast(device_type=feats.device.type, enabled=False):
            g, mh = self.motor(inp.float(), mh)
        return self.motor_out(g.float()).to(feats.dtype), mh

    # ---- live: moment by moment (identical equations) ----''')
rep('''        return (hs, like.new_zeros(B, self.C, self.G, self.G), 0), None''','''        return (hs, like.new_zeros(B, self.C, self.G, self.G), 0, (None, None)), None''')
rep('''        hs, _top, t = state; x = self._input(mel_t, fb); new = []''','''        hs, t = state[0], state[2]; mh = state[3][0] if len(state) > 3 else None; x = self._input(mel_t, fb); new = []''')
rep('''        return (new, torch.tanh(x.mean(2) if self.mouth_kind == 'mean' else x[:, :, self.G // 2:].mean(2) if self.mouth_kind == 'upper' else x[:, :, -1]), t + 1), None
    def speak_logits(self, state): return self.mouth(state[1].flatten(1))''','''        top = torch.tanh(x.mean(2) if self.mouth_kind == 'mean' else x[:, :, self.G // 2:].mean(2) if self.mouth_kind == 'upper' else x[:, :, -1]); sp = None
        if self.motor_n: sp, mh = self._speech(top.flatten(1)[:, None], fb[:, None], mh); sp = sp[:, 0]
        return (new, top, t + 1, (mh, sp)), None
    def speak_logits(self, state):
        said = self.mouth(state[1].flatten(1))
        return said + state[3][1] if (len(state) > 3 and state[3][1] is not None) else said''')
rep('''        if any(r != 1 for r in self.rates): return None''','''        if any(r != 1 for r in self.rates) or self.motor_n: return None''')
ast.parse(s)
t=open('stream.py',encoding='utf8').read()
i=t.index('import pipes; return pipes.StreamPipe('); line=t[i:t.index('\n',i)]
assert line.endswith(')'), line[-80:]; t=t.replace(line,line[:-1]+', motor=cfg.get("motor", 0))')
a='cfg = dict(core="pipe", stride=a.stride,'
assert t.count(a)==1; t=t.replace(a,'cfg = dict(core="pipe", motor=a.motor, stride=a.stride,')
b='ap.add_argument("--grow", action="store_true",'
assert t.count(b)==1; t=t.replace(b,'ap.add_argument("--motor", type=int, default=0, help="pipes: size of a recurrent SPEECH AREA between the brain and the mouth (0 = none)"); '+b)
ast.parse(t)
c=open('chat_fast.py',encoding='utf8').read()
x='self.parallel = hasattr(m, "_chunk") and all(r == 1 for r in getattr(m, "rates", [1]))'
assert c.count(x)==1; c=c.replace(x,x+' and not getattr(m, "motor_n", 0)'); ast.parse(c)
open('pipes.py','w',encoding='utf8').write(s); open('stream.py','w',encoding='utf8').write(t); open('chat_fast.py','w',encoding='utf8').write(c); print('patched')
