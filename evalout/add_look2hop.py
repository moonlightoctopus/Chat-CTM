exec(open("evalout/add_listen.py").read().split('\npatch("pipes.py"')[0])
patch("listen_mem.py", [
    ("post=256, ptr=0):\n        super().__init__()\n        self.heads, self.dh, self.d, self.ptr = heads, dh, d, ptr\n",
     """post=256, ptr=0, look2=False):
        super().__init__()
        self.heads, self.dh, self.d, self.ptr, self.look2 = heads, dh, d, ptr, look2
        if look2:   # A SECOND LOOK, before the main one: first find a clue in what it heard (its sound and WHERE it was), then let that steer where the main look goes
            self.find_q = nn.Linear(h_dim, 2 * dh); self.find_k = nn.Linear(d, 2 * dh); self.find_v = nn.Linear(d, 2 * dh)
            self.find_pk = nn.Linear(2 * NPOS, 2 * dh, bias=False); self.find_pv = nn.Linear(2 * NPOS, 2 * dh, bias=False)
            self.steer = nn.Linear(2 * dh + h_dim, 192); self.steer2 = nn.Linear(192, heads * dh)
            nn.init.zeros_(self.steer2.weight); nn.init.zeros_(self.steer2.bias)      # no effect at first: a model with one look carries on unchanged
"""),
    ("    def _entry(self, mel, sil, heard, p):",
     '''    def _steer(self, h1, ka, va, mask):
        """h1 (B,t,h), find keys/values (B,s,2*dh), allowed (B,1,t,s) -> what to add to the main query (B,t,heads*dh)"""
        B, T = h1.shape[:2]; two = lambda x: x.view(B, x.shape[1], 2, self.dh).transpose(1, 2)
        q = self.find_q(h1)
        got = F.scaled_dot_product_attention(two(q), two(ka.to(q.dtype)), two(va.to(q.dtype)), attn_mask=mask).transpose(1, 2).reshape(B, T, -1)
        return self.steer2(torch.tanh(self.steer(torch.cat([got, h1.to(got.dtype)], -1))))

    def _entry(self, mel, sil, heard, p):'''),
    # ---- training path
    ("        z = k.new_zeros(B, 1, k.shape[-1]); k = torch.cat([z, k], 1); val = torch.cat([z, val], 1)\n",
     """        z = k.new_zeros(B, 1, k.shape[-1]); k = torch.cat([z, k], 1); val = torch.cat([z, val], 1)
        if self.look2:
            ps = self._pos(clock).to(v.dtype); za = k.new_zeros(B, 1, 2 * self.dh)
            ka = torch.cat([za, (self.find_k(v) + self.find_pk(ps)).to(za.dtype)], 1); va = torch.cat([za, (self.find_v(v) + self.find_pv(ps)).to(za.dtype)], 1)
            q = q + self._steer(h1.to(v.dtype), ka, va, mask).to(q.dtype)
"""),
    # ---- live path
    ("clocks=torch.zeros(B, SPAN, device=dev), acc=", "clocks=torch.zeros(B, SPAN, device=dev), ka=torch.zeros(B, SPAN, 2 * self.dh, device=dev), va=torch.zeros(B, SPAN, 2 * self.dh, device=dev), acc="),
    ('        z = K.new_zeros(B, 1, K.shape[-1])\n',
     """        z = K.new_zeros(B, 1, K.shape[-1])
        KA, VA = st["ka"], st["va"]
        if self.look2:
            ps = self._pos(clock).float(); KA[:, i] = self.find_k(v) + self.find_pk(ps); VA[:, i] = self.find_v(v) + self.find_pv(ps)
            za = KA.new_zeros(B, 1, 2 * self.dh)
            q = q + self._steer(h1.float()[:, None], torch.cat([za, KA[:, :n]], 1), torch.cat([za, VA[:, :n]], 1), mask)[:, 0]
"""),
    ("new = dict(v=win[:, 1:], k=K, val=V, turn=turn, clocks=clocks,", "new = dict(v=win[:, 1:], k=K, val=V, turn=turn, ka=KA, va=VA, clocks=clocks,"),
])
patch("pipes.py", [("import listen_mem; self.listen = listen_mem.ListenMem(C * G * G, motor, n_mel)", "import listen_mem; self.listen = listen_mem.ListenMem(C * G * G, motor, n_mel, look2=(listen >= 2))")])
patch("stream.py", [
    ('pipe_listen=int(a.listen), ', 'pipe_listen=(2 if a.look2 else int(a.listen)), '),
    ('ap.add_argument("--listen", action="store_true",', 'ap.add_argument("--look2", action="store_true", help="listening memory with a SECOND look (find a clue, then look next to it)"); ap.add_argument("--listen", action="store_true",'),
])
