"""python evalout/test_area.py ckpt.pt : the hearing area added to a warm model changes nothing at first; training and live paths agree (also with a non-zero area)."""
import json, random, sys, torch
sys.path.insert(0, ".")
import stream as S_
torch.set_num_threads(6); S_.COT_MAP.update(json.load(open("cot_map_t4r.json")))
ck = torch.load(sys.argv[1], map_location="cpu"); cfg = ck["cfg"]; st = ck["stats"]; S_.STRIDE = 2; S_.S = 2; S_.LATENCY = 12
sil = (st["floor"] - st["mean"]) / st["std"]
old = S_.build(cfg); old.load_state_dict(ck["model"]); old.eval(); old.spont = 0.0; old.silence.copy_(sil)
new = S_.build(dict(cfg, pipe_area=1)); r = new.load_state_dict(ck["model"], strict=False); new.eval(); new.spont = 0.0; new.silence.copy_(sil)
print("missing", r.missing_keys, "| unexpected", r.unexpected_keys, "| area params", sum(p.numel() for p in new.hear_area.parameters()))
its = S_.load_items_norm("data_und_col.pt", ["v0"], 2, st)[:3]
ss = [S_.make_stream([it], sil[None], 1, S_._Seq([it], 5 + i), splice=False) for i, it in enumerate(its)]
T = max(len(x[0]) for x in ss); M = torch.stack([torch.cat([x[0], sil[None].expand(T - len(x[0]), -1)]) for x in ss]); FB = torch.stack([torch.cat([x[1], torch.full((T - len(x[1]),), S_.NONE)]) for x in ss])
with torch.no_grad():
    a, b = old(M, FB), new(M, FB)
    print("zero start: said diff %.2e, heard diff %.2e" % ((a[0] - b[0]).abs().max(), (a[1] - b[1]).abs().max()))
    torch.manual_seed(1); torch.nn.init.normal_(new.hear_area.out.weight, 0, 0.3)
    f = new(M, FB)
    x, h = new.zero_state(3, M); said = []
    for t in range(T):
        x, h = new.step(x, h, M[:, t], FB[:, t]); said.append(new.speak_logits(x))
    said = torch.stack(said, 1)
    print("area changes the output by %.2e | training path vs live path: %.2e (relative to %.1f)" % ((f[0] - a[0]).abs().max(), (f[0] - said).abs().max(), f[0].abs().max()))
    hl_f = f[1]; st2 = None
    hs = [M.new_zeros(3, new.C, new.G, new.G, new.G) for _ in range(new.L)]; H = new._chunk(M, FB, *hs)[1]
    steps = []
    for t in range(T):
        more, st2 = new.hear_area.step(H[:, t], M[:, t, :40], new.silence, st2); steps.append(new.hear_head(H[:, t]) + more)
    print("heard letters, whole vs moment by moment: %.2e" % (hl_f - torch.stack(steps, 1)).abs().max())
    def live(m):
        x, h = m.zero_state(3, M); out = []
        for t in range(T):
            x, h = m.step(x, h, M[:, t], FB[:, t]); out.append(m.speak_logits(x))
        return torch.stack(out, 1)
    for name, m, whole in (("old model", old, a[0]), ("with area", new, f[0])):
        d = (whole - live(m)).abs()
        print("%s: whole vs live max %.2e, median %.2e, same letter %.4f, worst moments %s" % (name, d.max(), d.median(), (whole.argmax(-1) == live(m).argmax(-1)).float().mean(), sorted(set((d.amax(-1) > 0.05).nonzero()[:, 1].tolist()))[:10]))
