exec(open("evalout/add_listen.py", encoding="utf8").read().split('patch("pipes.py"')[0])
s = open("stream.py", encoding="utf8").read()
i = s.find('        m.load_state_dict(keep, strict=False); print(f"init: {len(keep)} tensors from {a.init}'); j = s.find("\n", i); line = s[i:j]
patch("stream.py", [(line + "\n", line + "\n" +
    '        if getattr(m, "hear_area", None) is not None and not any(k_.startswith("hear_area.") for k_ in keep) and os.path.isfile("hear_pre.pt"):      # a hearing area pre-trained on the PC (evalout/hear_pre.py)\n'
    '            hp_ = torch.load("hear_pre.pt", map_location=dev); m.hear_area.load_state_dict({k_: v_ for k_, v_ in hp_.items() if not k_.startswith("lin.")}); m.hear_head.load_state_dict({"weight": hp_["lin.weight"], "bias": hp_["lin.bias"]})\n'
    '            print("init: hearing area + hearing head from hear_pre.pt", flush=True)\n')])
