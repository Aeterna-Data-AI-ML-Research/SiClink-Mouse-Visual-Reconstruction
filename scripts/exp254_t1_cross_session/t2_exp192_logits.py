"""EXP254: rebuild the EXP192 Task 2 test logits for one mouse and save them. Read-only copy of run_exp192_package.main:
same code path and the same parity checks against the shipped EXP168/EXP182 packages, but it writes no package.
Run from the main checkout: PYTHONPATH=. python t2_exp192_logits.py mice1
"""
import sys
from pathlib import Path
import numpy as np
import scripts.run_exp192_package as p
OUT = Path(__file__).resolve().parents[2] / 'runs/exp254_t1_cross_session'


def main(mouse):
    pkg, r, e168, e182, G = p.pkg, p.r, p.e168, p.e182, p.G; lock = r.GATE['refit_lock']; tau = float(lock['tau']); e168.TAU = tau
    pics = ((np.load(p.ROOT / 'data/official_dataset/train/pictures.npz')['images'] >= 128) * 255).astype('B')
    U2 = np.asarray(np.load(pkg.RUNS / 'exp40_expected_utility/utility_ffull.npy'), np.float32); H = r.tens(np.load(r.CACHE / 'kernel_full.npz')['H'])
    cand = np.unpackbits(np.frombuffer(pkg.zlib.decompress(p.base64.b64decode(Path('siclink/exp28_krr_assign/data/CAND_BITS.b64').read_text())), dtype='B')).reshape(340, 64, 64) * 255
    kernel, _ = pkg.prepare_stimuli(pics, cand); ink = pics.reshape(G, 16, 4, 16, 4).mean((2, 4)).reshape(G, -1).astype(np.float32); ink -= ink.mean(0)
    ink = r.tens(16 * ink / np.maximum(np.linalg.norm(ink, axis=1, keepdims=True), 1e-8))
    with p.zipfile.ZipFile(p.PARENT / 'submission.zip') as z: parent = {Path(n).stem: z.read(n) for n in z.namelist() if 'task2' in n}
    tr = [pkg.load_train(mouse, s) for s in pkg.SESSIONS]; xt, bt, ids = r.load_task2(mouse); live = np.load(r.CACHE / f't2_{mouse}.npz')
    L_ship0, L_base = pkg.live_fused(mouse, tr, xt, bt, ids, U2, H, ink, lock); assert ((p.posterior(L_ship0, tau) @ U2.T).argmax(1) == live['idx']).all(); Ls = []
    for k in (0, -2, -1, 1, 2):
        xk = p.transform(xt, 'shift', k); L, Lb, ct = p.fused_variant(mouse, tr, xt, xk, bt, ids, H, ink, lock); counts = [x[0].sum(-1).astype(np.float32) for x in tr] + [xk.sum(-1).astype(np.float32)]
        L_live = e168.selftrain_L(e168.Day(counts, [0, 1, 2, 3], 4, kernel), L, L_base, U2, *e168.parse_key(p.LIVE_SETTING)[1:]); P0, pl = e168.mbr(L_live, U2); lday = e182.LdaDay(ct, kernel)
        Ls.append(L_live + p.ALPHA * p.add_evidence(L_base, lday.z_st(*e168.pseudo(P0, pl, p.RHO), p.KAP), None))
        if k == 0:
            q = e168.mbr(Ls[0], U2)[1]; bad = sum(not np.array_equal(pkg.image(parent[s]), pics[i]) for s, i in zip(ids, q)); print(mouse, 'rows differing from the shipped EXP182 package:', bad, flush=True); assert bad == 0
    L = np.mean(Ls, 0).astype(np.float32); P, pick = e168.mbr(L, U2)
    np.savez(OUT / f't2_exp192_{mouse}.npz', logits=L, posterior=np.asarray(P, 'f4'), pick=pick, ids=np.asarray(ids).astype(str), tau=tau); print(mouse, 'saved', L.shape, 'distinct picks', len(np.unique(pick)), flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
