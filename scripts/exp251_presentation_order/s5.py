# Does the unlabelled Task 2 day (session 5) follow the sequence recovered from sessions 1-4? Labels = our own EXP192 predictions.
import io, sys, zipfile
import numpy as np
from PIL import Image
import em
from em import G, ROW
m = sys.argv[1]; R = '/Volumes/pics/kaggle/SiClink/Untitled/'
if __name__ == '__main__':
    z = np.load(f'test_task2_{m}_5.npz'); assert (np.diff(z['gp']) == 4).all()
    np.savez(f'train_{m}g_5.npz', C=z['C'], y=np.repeat(np.arange(G), 4))        # "glyph" = anonymous test group
    im = np.load(R + 'data/official_dataset/train/pictures.npz')['images'] >= 128; key = {np.packbits(a).tobytes(): i for i, a in enumerate(im)}
    zf = zipfile.ZipFile(R + 'submissions/exp192_t2_window_tta/submission.zip'); names = {n.split('/')[-1]: n for n in zf.namelist()}
    lab = np.array([key.get(np.packbits(np.asarray(Image.open(io.BytesIO(zf.read(names[f'{i}.png'])))) >= 128).tobytes(), -1) for i in z['ids']])
    np.save(f'lab_{m}.npy', lab); em.prep.__globals__['T0'] = 0
    np.save(f'pi_flat{m}.npy', np.full((G, G), ROW / G, np.float32)); S = em.rec((f'{m}g_5', f'flat{m}'))
    np.fill_diagonal(S, np.nan); S -= np.nanmean(S, 1, keepdims=True); S -= np.nanmean(S, 0, keepdims=True); np.fill_diagonal(S, 0); np.save(f'S5_{m}.npy', S)
    p = np.load('pi_all.npy'); ok = lab >= 0; q = np.where(ok[:, None] & ok[None], p[lab][:, lab], 0); np.fill_diagonal(q, 0)
    print(m, 'labels matched', ok.sum(), 'distinct', len(np.unique(lab[ok])))
    rng = np.random.default_rng(0)
    for lo in (.9, .5, .2):
        a, b = np.where(q >= lo); v, r = S[a, b], S[b, a]; pr = rng.permutation(G)
        print(f'  session-5 evidence for recovered links p>{lo}: n={len(a)} forward {v.mean():+.3f} +- {v.std()/np.sqrt(len(a)):.3f} | reversed {r.mean():+.3f} | random groups {S[pr[a], pr[b]].mean():+.3f}')
