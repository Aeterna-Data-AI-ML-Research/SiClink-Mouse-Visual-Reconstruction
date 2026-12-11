"""Task 1: predict stimulus-conditioned population noise correlations for unseen glyphs."""
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.linalg import eigh
from scipy.special import softmax

from scripts.run_exp149c_t1_shrink import load_fold
from siclink.exp28_krr_assign.baseline import load_block
from siclink.exp99_t1_cal.audit import centered, exact, posterior, stats
from siclink.paths import ALLOW_KAGGLE_SUBMIT

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/t1_repeat_cofluctuation'
WINDOWS = [(3, 7), (7, 11), (11, 16), (16, 23)]
WEIGHT = .10
SEED = 19604


def visual_neighbors(known, candidates):
    def features(images):
        coarse = images.reshape(-1, 16, 4, 16, 4).mean((2, 4))
        return np.stack((coarse, *np.gradient(coarse, axis=(1, 2))), axis=1).reshape(len(images), -1)
    train, gallery = features(known), features(candidates)
    mean = train.mean(0)
    def normalized(x):
        x = x - mean
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
    sim = normalized(gallery) @ normalized(train).T
    k = min(64, len(train))
    near = np.argpartition(sim, -k, axis=1)[:, -k:]
    return near, softmax(np.take_along_axis(sim, near, axis=1) / .1, axis=1)


def correlation_evidence(source, query, neighbors):
    def residual(counts):
        x = 2 * np.sqrt(np.asarray(counts, dtype=np.float32) + .375)
        return x - x.mean(1, keepdims=True)
    fit, held = residual(source), residual(query)
    flat = fit.reshape(-1, fit.shape[-1])
    cov = flat.T @ flat / (len(fit) * (fit.shape[1] - 1))
    dim = min(12, len(flat)-len(fit), cov.shape[0])
    eig, axes = eigh(cov, subset_by_index=(len(cov)-dim, len(cov)-1))
    basis = axes / np.sqrt(np.maximum(eig, 1e-5))
    def scatters(x):
        p = x @ basis
        with np.errstate(invalid='ignore'):
            scatter = p.transpose(0, 2, 1) @ p / (p.shape[1]-1)
        if not np.isfinite(scatter).all():
            raise FloatingPointError("Nonfinite repeat scatter")
        return scatter
    near, weights = neighbors
    predicted = np.einsum('ij,ijkl->ikl', weights, scatters(fit)[near])
    predicted = .5 * predicted + .5 * np.eye(dim)[None]
    # Compare full and diagonal Gaussian scatter likelihoods with the same variances.
    diag = np.diagonal(predicted, axis1=1, axis2=2)
    prec = np.linalg.inv(predicted)
    prec[:, np.arange(dim), np.arange(dim)] -= 1 / diag
    log_ratio = np.linalg.slogdet(predicted)[1] - np.log(diag).sum(1)
    sc = scatters(held)
    result = (-.5*(held.shape[1]-1)*(np.einsum('qij,gij->qg', sc, prec)+log_ratio)).astype('f')
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite correlation evidence")
    return result


def demo_smoke():
    root = ROOT/'data/demo_dataset'
    entry = next(e for e in json.loads((root/'catalog.json').read_text())['blocks'] if e.get('task')=='task1' and e['mouse']=='mice1')
    x = load_block(root/entry['path'],entry['n_units'],WINDOWS)['X'].reshape(5,4,-1)
    pics = np.load(root/'train/pictures.npz')['images']
    near = visual_neighbors(pics[:3],pics[3:5])
    s = correlation_evidence(x[:3],x[3:],near)
    assert s.shape==(2,2) and np.isfinite(s).all()
    np.testing.assert_allclose(correlation_evidence(x[:3],x[3:][::-1],near),s[::-1],atol=1e-5)


def run_fold(f, pool):
    root = ROOT/'data/official_dataset'
    entries = json.loads((root/'catalog.json').read_text())['blocks']
    cached = ROOT/f'.cache_tmp/exp84_v3/cache_decode_f{f}.npz'
    with np.load(cached) as z:
        unseen, msi = z['unseen'],z['msi']
    known = np.setdiff1d(np.arange(2748), unseen)
    assert len(known)==2408 and len(np.unique(unseen))==340
    fd = load_fold(f,'exp44_unseen_utility')
    pics = np.load(root/'train/pictures.npz')['images']
    gallery = np.load(ROOT/'runs/exp56_render_transfer/rendered.npz')['published'].reshape(2,340,64,64)[f-4]
    near = visual_neighbors((pics[known]>=128)*255,gallery)
    rng = np.random.default_rng(SEED+f)
    choices = {arm:[[],[]] for arm in ('locked','real','shuffled')}
    for (m, s),(mi,L) in zip(msi,fd['blocks']):
        assert mi==m
        e=next(e for e in entries if e['split']=='train' and e['mouse']==f'mice{m+1}' and e['session']==f'session{s+1}')
        raw=load_block(root/e['path'],e['n_units'],WINDOWS)
        order=np.lexsort((raw['ids'].astype(str),raw['y']))
        assert np.array_equal(raw['y'][order],np.repeat(np.arange(2748),4))
        block=raw['X'][order].reshape(2748,4,-1)
        shuffled_rows=rng.permutation(340)
        src=block[known]
        evidence=correlation_evidence(src,block[unseen[shuffled_rows]],near)
        L=L[shuffled_rows]
        evidence=centered(evidence)
        scaled=evidence*(centered(L).std()/max(evidence.std(),1e-8))
        # Rotate the complete candidate identity map independently of the query order.
        decoy=scaled[:,rng.permutation(340)]
        for arm,logits in [('locked',L),('real',L+WEIGHT*scaled),('shuffled',L+WEIGHT*decoy)]:
            pred=(posterior(logits,(.16,.12)[m]) @ fd['U'].T).argmax(1)
            choices[arm][m].append(pred[np.argsort(shuffled_rows)])
    assert all(np.asarray(p).shape==(2,4,340) for p in choices.values())
    memo_path=ROOT/f'.cache_tmp/exp100_safe/gate_memo{f}.npy'
    memo=np.load(memo_path).copy() if memo_path.is_file() else np.full((340,340),np.nan)
    vals={}
    for arm,mice in choices.items():
        vals[arm]=np.array([exact(p,np.arange(340),fd['pix'],fd['imgs'],memo,pool).mean(0) for p in mice])
    ref=json.loads((ROOT/'runs/exp149d_t1_shrink_z/REPORT.json').read_text())['shipped_tau'][f'f{f}']
    np.testing.assert_allclose(vals['locked'].mean(1),[ref[m]['base'] for m in ('mice1','mice2')],atol=.001,rtol=0)
    return {arm:{'per_mouse':v.mean(1).tolist(),'ocf':float(v.mean()),'paired':stats(v,vals['locked']),
                 'changed':int(np.sum(np.array(choices[arm])!=np.array(choices['locked'])))}
            for arm,v in vals.items()}


def main():
    assert ALLOW_KAGGLE_SUBMIT is False
    demo_smoke()
    OUT.mkdir(exist_ok=True,parents=True)
    report_path = OUT/'report.json'
    report = json.loads(report_path.read_text()) if report_path.exists() else dict(folds={},demo='shape and permutation smoke on 20 real demo repeats, grouped into five chunks; no validation score',weight=WEIGHT,seed=SEED,axes=12,neighbors=64,shrink_to_identity=.5,windows_10ms=WINDOWS,metric='official PNG OCF; bootstrap clustered by source glyph across sessions and mice',target='EXP192 Task 1 frozen .16/.12; both confirmation folds, fixed weight')
    with ThreadPoolExecutor(max_workers=4) as pool:
        for f in (4,5):
            if str(f) not in report['folds']:
                report['folds'][str(f)]=run_fold(f,pool)
                report_path.write_text(json.dumps(report,indent=2))
            print(f,report['folds'][str(f)],flush=True)
    report['advance']=all(rows['real']['paired']['delta']>=.3 and rows['real']['paired']['z']>=2.5 and rows['real']['ocf']>rows['shuffled']['ocf'] for rows in report['folds'].values())
    report_path.write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
