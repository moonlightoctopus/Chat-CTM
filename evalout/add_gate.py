exec(open("evalout/add_listen.py", encoding="utf8").read().split('patch("pipes.py"')[0])
patch("listen_mem.py", [
('            nn.init.zeros_(self.rc_out.weight); nn.init.zeros_(self.rc_out.bias)    # no effect at first: a warm-started brain behaves exactly as before\n',
 '            nn.init.zeros_(self.rc_out.weight); nn.init.zeros_(self.rc_out.bias)    # no effect at first: a warm-started brain behaves exactly as before\n        if recall == 2:                                                             # RETRIEVAL GATE (prefrontal control): the speech area decides when to use what was recalled; starts almost fully open\n            self.rc_gate = nn.Linear(h_dim, 1); nn.init.zeros_(self.rc_gate.weight); nn.init.constant_(self.rc_gate.bias, 4.0)\n'),
('        return self.rc_out(got.to(v.dtype))\n', '        out = self.rc_out(got.to(v.dtype))\n        return out * torch.sigmoid(self.rc_gate(h1.to(v.dtype))) if self.recall == 2 else out\n'),
('        return self.rc_out(got), dict(rk=K, rv=V, rt=T_, rn=n)\n', '        out = self.rc_out(got)\n        if self.recall == 2: out = out * torch.sigmoid(self.rc_gate(h1))\n        return out, dict(rk=K, rv=V, rt=T_, rn=n)\n')])
patch("pipes.py", [('recall=bool(recall))\n', 'recall=int(recall))\n')])
patch("stream.py", [
('pipe_recall=int(a.recall_mem), ', 'pipe_recall=int(a.recall_mem) * (2 if a.recall_gate else 1), '),
('    isfast_ = lambda n_: n_.split(".")[0] in fast_ or (new_rc_ and n_.startswith("listen.rc_"))\n    if fast_ or new_rc_:',
 '    new_gate_ = a.recall_mem and a.recall_gate and not (a.init and any(k_.startswith("listen.rc_gate") for k_ in keep))\n    isfast_ = lambda n_: n_.split(".")[0] in fast_ or (new_rc_ and n_.startswith("listen.rc_")) or (new_gate_ and n_.startswith("listen.rc_gate"))\n    if new_gate_: print("retrieval gate is new in this run", flush=True)\n    if fast_ or new_rc_ or new_gate_:'),
('ap.add_argument("--recall_test", default=None,', 'ap.add_argument("--recall_gate", action="store_true", help="with --recall_mem: the speech area can shut retrieval off"); ap.add_argument("--recall_test", default=None,')])
