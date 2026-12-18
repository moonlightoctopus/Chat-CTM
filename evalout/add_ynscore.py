exec(open("evalout/add_listen.py", encoding="utf8").read().split('patch("pipes.py"')[0])
patch("stream.py", [("            else: ex += got == reply\n    m.train(); return ex / max(tot, 1)",
                     "            elif COT_MAP and reply.split()[-1:] in ([\"yes\"], [\"no\"]) and len(reply.split()) > 1: ex += got.split()[-1:] == reply.split()[-1:]   # looked-up fact, then yes/no: the verdict counts\n            else: ex += got == reply\n    m.train(); return ex / max(tot, 1)")])
