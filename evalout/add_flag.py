exec(open("evalout/add_listen.py").read().split('\npatch("pipes.py"')[0])
patch("stream.py", [('    if a.init and not os.path.isfile(a.init): raise SystemExit(', '    a.listen = a.listen or a.look2                                          # two looks are a listening memory too\n    if a.init and not os.path.isfile(a.init): raise SystemExit(')])
