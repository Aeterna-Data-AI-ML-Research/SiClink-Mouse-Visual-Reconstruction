"""EXP256: starting posterior for the real Task 2 session from our own EXP192 decoder (time shift 0 only), saved without the byte-parity assertion.
Run from the main checkout with PYTHONPATH=. ; writes only to runs/exp256_order_v2/t2_start_{mouse}.npz. usage: t2_start.py mice2"""
import sys, time
from pathlib import Path
import numpy as np
import scripts.run_exp192_package as p
OUT = Path(__file__).resolve().parents[2] / 'runs/exp256_order_v2'
def main(mouse):
    t0 = time.time(); pkg, r, e168, e182, G = p.pkg, p.r, p.e168, p.e182, p.G; lock = r.GATE['refit_lock']; tau = float(lock['tau']); e168.TAU = tau
    pics = ((np.load(p.ROOT / 'data/official_dataset/train/pictures.npz')['images'] >= 128) * 255).astype('B')
    U2 = np.asarray(np.load(pkg.RUNS / 'exp40_expected_utility/utility_ffull.npy'), np.float32); H = r.tens(np.load(r.CACHE / 'kernel_full.npz')['H'])
    cand = np.unpackbits(np.frombuffer(pkg.zlib.decompress(p.base64.b64decode(Path('siclink/exp28_krr_assign/data/CAND_BITS.b64').read_text())), dtype='B')).reshape(340, 64, 64) * 255
    kernel, _ = pkg.prepare_stimuli(pics, cand); ink = pics.reshape(G, 16, 4, 16, 4).mean((2, 4)).reshape(G, -1).astype(np.float32); ink -= ink.mean(0)
    ink = r.tens(16 * ink / np.maximum(np.linalg.norm(ink, axis=1, keepdims=True), 1e-8))
    tr = [pkg.load_train(mouse, s) for s in pkg.SESSIONS]; xt, bt, ids = r.load_task2(mouse)
    L, Lb, ct = p.fused_variant(mouse, tr, xt, xt, bt, ids, H, ink, lock); counts = [x[0].sum(-1).astype(np.float32) for x in tr] + [xt.sum(-1).astype(np.float32)]
    L_live = e168.selftrain_L(e168.Day(counts, [0, 1, 2, 3], 4, kernel), L, Lb, U2, *e168.parse_key(p.LIVE_SETTING)[1:]); P0, pl = e168.mbr(L_live, U2); lday = e182.LdaDay(ct, kernel)
    F = L_live + p.ALPHA * p.add_evidence(Lb, lday.z_st(*e168.pseudo(P0, pl, p.RHO), p.KAP), None); P, pick = e168.mbr(F, U2)
    np.savez(OUT / f't2_start_{mouse}.npz', logits=np.asarray(F, 'f4'), base=np.asarray(L, 'f4'), pick=np.asarray(pick), ids=np.asarray(ids).astype(str), tau=tau); print(mouse, F.shape, 'tau', tau, f'{time.time()-t0:.0f}s', flush=True)
main(sys.argv[1])
