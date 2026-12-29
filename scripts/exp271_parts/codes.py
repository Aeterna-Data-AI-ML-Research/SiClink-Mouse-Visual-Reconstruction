"""EXP271: which character is each of the 29,628 font pictures of the practice set (2,748 training pictures + 26,880 other characters of Source Han Sans SC, pool.py kinds 0 and 1)?
pool.npz keeps no codes; the renders of EXP227 (rest*.npz: chars + images) do, so every picture is looked up by its pixels (training pictures: nearest render, at most 12 different pixels).
Public font and training pictures only.      usage: codes.py   -> /tmp/siclink262/base_codes.npz (code, 0 = not found)"""
import glob
import numpy as np
U = '/Volumes/pics/kaggle/SiClink/Untitled/runs/exp227_cleanroom_t1/'
z = np.load('/tmp/siclink260/pool.npz'); base = z['images'][z['kind'] <= 1]; N = 2748
chars, imgs = [], []
for f in sorted(glob.glob(U + 'rest*.npz')):
    r = np.load(f); o = np.array([ord(c) for c in r['chars']])
    k = ((o >= 0x4e00) & (o <= 0x9fff)) | ((o >= 0x3400) & (o <= 0x4dbf)) | ((o >= 0x20000) & (o <= 0x323af))
    chars.append(o[k]); imgs.append(r['images'][k])
chars, imgs = np.concatenate(chars), np.concatenate(imgs)
where = {x.tobytes(): c for x, c in zip(imgs, chars)}
code = np.array([where.get(x.tobytes(), 0) for x in base])
A = (imgs >= 128).reshape(len(imgs), -1).astype('f4'); a = A.sum(1)
for i in np.flatnonzero(code[:N] == 0):                                 # training pictures: the hosts' own files, a few pixels may differ from our render
    b = (base[i] >= 128).ravel().astype('f4'); d = a + b.sum() - 2 * A @ b; j = int(d.argmin())
    if d[j] <= 12: code[i] = chars[j]
print(f'codes found: training pictures {int((code[:N] > 0).sum())} of {N}, other font pictures {int((code[N:] > 0).sum())} of {len(code) - N}; different codes {len(set(code[code > 0]))}')
np.savez('/tmp/siclink262/base_codes.npz', code=code)
