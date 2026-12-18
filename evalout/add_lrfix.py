exec(open("evalout/add_listen.py", encoding="utf8").read().split('patch("pipes.py"')[0])
patch("stream.py", [(
    '    fast_ = [n_ for n_ in ("listen", "hear_area") if getattr(m, n_, None) is not None]\n',
    '    had_ = {k_.split(".")[0] for k_ in keep} if a.init else set()          # 5x ONLY for a part the starting checkpoint does not have yet: kept on in every continuation run it made those weights grow without end (hear_area 220 -> 332, listen 209 -> 310 over four runs) until hearing broke (hear-ctc .28 -> .75)\n    fast_ = [n_ for n_ in ("listen", "hear_area") if getattr(m, n_, None) is not None and n_ not in had_]\n    print(f"added parts learning 5x faster (new in this run): {fast_ or \'none\'}", flush=True)\n')])
