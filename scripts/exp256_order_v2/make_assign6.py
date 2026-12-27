"""EXP264: writes assign6.py = assign5.py with option more=COLUMNS (clues6.py), e.g. more=0 (time only), more=0,2,3; passes known in the rehearsal: free=, for the real data: rfree="""
s = open('assign5.py').read()
def rep(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a); s = s.replace(a, b)
rep('"""EXP263: assign4.py', '"""EXP264: assign5.py with the clues of clues6.py inside the matching (more=COLUMNS; more= : exactly assign5.py). Written by make_assign6.py.\nEXP263: assign4.py')
rep("cut='0', first='')", "cut='0', first='', more='')")
rep("        p = z['p'].astype('f8')\n", """        if opt['more']:
            f6 = OUT / f'clue6_{gaps}_{free}_{m}_{j}.npy'
            if not f6.exists():
                import clues6
                c6, info = clues6.clues(m, j, gap, h, free)
                np.save(f6, c6); print(f'clues of recording {j}: share of the rest explained by the state, by tau', np.round(info, 4), flush=True)
            c6 = np.load(f6)[:, :, [int(q) for q in opt['more'].split(',')]].astype('f8')
            assert np.isfinite(c6).all()
            X = np.concatenate([X, c6 - c6.mean(1, keepdims=True)], 2)
        p = z['p'].astype('f8')
""")
rep("more='')", "more='', more7='', b7='')")
rep("        p = z['p'].astype('f8')\n", """        if opt['more7']:
            f7 = OUT / f"clue7_{gaps}_{free}_{m}_{j}{opt['b7']}.npy"
            if not f7.exists():
                import clues7
                c7, info = clues7.clues(m, j, gap, clues7.sets(m, gaps), free, int(opt['b7'][2:] or 2))
                np.save(f7, c7); print(f'clues of recording {j}: character mean, state, ridge, state without neighbours, ridge', info, flush=True)
            c7 = np.load(f7)[:, :, [int(q) for q in opt['more7'].split(',')]].astype('f8')
            assert np.isfinite(c7).all() and len(c7) == n
            X = np.concatenate([X, c7 - c7.mean(1, keepdims=True)], 2)
        p = z['p'].astype('f8')
""")
rep("b7='')", "b7='', more8='', t8='')")
rep("        p = z['p'].astype('f8')\n", """        if opt['more8']:
            c8 = np.load(OUT / f"clue8{opt['t8']}_{gaps}_{free}_{m}_{j}.npy")[:, :, [int(q) for q in opt['more8'].split(',')]].astype('f8')
            assert np.isfinite(c8).all() and len(c8) == n
            X = np.concatenate([X, c8 - c8.mean(1, keepdims=True)], 2)
        p = z['p'].astype('f8')
""")
rep("t8='')", "t8='', quick='0')")
rep("GRID = [(a, a * b) for a in (.75, .85, .95) for b in (.8, 1., 1.25)]", "GRID = [(a, a * b) for a in (.75, .85, .95) for b in (.8, 1., 1.25)] if opt['quick'] == '0' else [(.85, .85 * 1.25)]      # quick=1: the strength that was always chosen")
rep("quick='0')", "quick='0', add='')")
rep("        p = z['p'].astype('f8')\n", """        for q_ in [q for q in opt['add'].split('+') if q]:                    # add=8c:0,1,2+9:0,1   columns of clue files made before (clues8.py, clues9.py with the same gaps= and passes=)
            t_, k_ = q_.split(':')
            c_ = np.load(OUT / f"clue{t_}_{gaps}_{free}_{m}_{j}.npy")[:, :, [int(q) for q in k_.split(',')]].astype('f8')
            assert np.isfinite(c_).all() and len(c_) == n
            X = np.concatenate([X, c_ - c_.mean(1, keepdims=True)], 2)
        p = z['p'].astype('f8')
""")
open('assign6.py', 'w').write(s)
