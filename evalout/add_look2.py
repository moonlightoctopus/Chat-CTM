exec(open("evalout/add_listen.py").read().split('\npatch("pipes.py"')[0])
old = '''            words = reply.split(); hay = " " + say + " "; n = len(words)
            while n and " " + " ".join(words[:n]) + " " not in hay: n -= 1
            part = " ".join(words[:n])
            if len(part) < 3: continue
            j = hay.index(" " + part + " ")
            for i, c in enumerate(part):
                t = pend + LATENCY + i * S
                if c != " " and t < T: rb.append(b); rt.append(t); fr.append((j + i + 0.5) / max(1, len(say)))
'''
new = '''            words = reply.split(" "); hay = " " + say + " "; w = 0; at = 0      # 'at' = letter position of word w inside the reply
            while w < len(words):
                n = len(words) - w
                while n and " " + " ".join(words[w:w + n]) + " " not in hay: n -= 1
                part = " ".join(words[w:w + n])
                if len(part) >= 3 and (w == 0 or n >= 2):                       # the reply's first words, or two-or-more heard words in a row later on
                    j = hay.index(" " + part + " ")
                    for i, c in enumerate(part):
                        t = pend + LATENCY + (at + i) * S
                        if c != " " and t < T: rb.append(b); rt.append(t); fr.append((j + i + 0.5) / max(1, len(say)))
                else: n = 1
                at += len(" ".join(words[w:w + n])) + 1; w += n
'''
patch("stream.py", [(old, new)])
