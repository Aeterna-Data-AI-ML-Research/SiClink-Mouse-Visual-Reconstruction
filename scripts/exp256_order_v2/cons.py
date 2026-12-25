"""EXP256 diagnostic: use groups where two decoders agree (v10 and our start) to test the order in the Task 2 session with more pairs"""
p='s5link.py'; s=open(p).read()
s=s.replace("        grp, ok = g, c > .6\n","""        grp, ok = g, c > .6
        X2 = OUT.parent / 'exp252_neuroclip_t3'
        pix = (np.load('/Volumes/pics/kaggle/SiClink/Untitled/data/official_dataset/train/pictures.npz')['images'] >= 128).astype('u1')
        key = {q_.tobytes(): i_ for i_, q_ in enumerate(pix)}
        v_ = torch.as_tensor([key[(x >= 128).astype('u1').tobytes()] for x in np.load(X2 / 'v10_t1t2.npz')[f'task2_{m}_session5']], device=dev)
        pk = em.argmax(1)
        same = torch.where(pk == v_)[0]
        ok = torch.zeros(G, dtype=torch.bool, device=dev)
        ok[pk[same]] = True
        grp = grp.clone()
        grp[pk[same]] = same
        print(q, 'groups where both decoders agree', len(same))
""",1)
open(p,'w').write(s)
