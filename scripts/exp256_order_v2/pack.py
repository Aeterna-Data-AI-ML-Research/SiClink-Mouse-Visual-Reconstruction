"""EXP256: input files of the notebook (kaggle_kernels/siclink-task3-fusion/order_v2.py) and the reference images it must reproduce.

  pack.py out_dir task3_name task2_suffix_mouse1 task2_suffix_mouse2 chain rehearsal_name generator cut1 cut2
      task3_name       ctx_{name}_{mouse}_{1..4}.npy of the real decode (first 2,748 rows: Task 3 trials in file order), passes_{name}_{mouse}.npz
      task2_suffix     groups_{mouse}_5{suffix}.npz
      chain            joint_{chain}.npz, the order
      generator        synth_{generator}_sd0.pt"""
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, '../exp252_neuroclip_t3')
from nce import OUT
from synth import Net, Basis, DEV
from ocf_table import pix
from final import ids_of
from imgs import X2, G, M, TOP, hidden, sparse, dense

DATA1 = Path('/Volumes/pics/kaggle/SiClink/Untitled/data/official_dataset')

def draw(P, net, B, cut):
    """plain character where the answer is certain, generated image elsewhere"""
    x = (pix[P.argmax(1)] > .5).astype('u1') * 255
    k = np.where(P.max(1) < cut)[0]
    with torch.no_grad():
        for i in range(0, len(k), 64):
            q = k[i:i + 64]
            x[q] = (net(B(torch.as_tensor(P[q], device=DEV))) * 255).round().byte().cpu().numpy()
    return x


def code(out):
    """source of every step behind this package, without data, weights or machine paths"""
    A, B = Path('/Volumes/pics/kaggle/SiClink/wt-o3q3w6'), Path('/Volumes/pics/kaggle/SiClink/Untitled')
    F = [(f, f'this_work/{f.relative_to(A)}') for d in ('exp251_presentation_order', 'exp252_neuroclip_t3', 'exp253_shared_time', 'exp254_t1_cross_session', 'exp255_t1_gallery', 'exp256_order_v2', 'exp257_t1_clean', 'exp259_overnight') for f in (A / 'scripts' / d).rglob('*')]
    F += [(f, f'earlier_work/{f.relative_to(B)}') for d in ('siclink', 'scripts', 'fab', 'runs/exp227_cleanroom_t1', 'runs/exp206_215', 'runs/exp232_235', 'runs/exp241_245', 'configs') for f in (B / d).rglob('*')]
    n = 0
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        for f, name in F:
            if f.suffix not in ('.py', '.sh', '.md', '.yaml') or f.name.startswith('._') or '__pycache__' in name or not f.is_file() or f.stat().st_size > 400_000: continue
            if name.startswith('earlier_work/scripts/') and not re.search(r'exp(32|70|192|206|227)(?!\d)', f.name): continue      # only what the models here build on
            t = f.read_text(errors='replace')
            if f.name != 'pack.py' and SECRET.search(t):
                print('left out, looks like a credential:', name)
                continue
            for a, b in ((str(A), '/path/to/this_work'), (str(B), '/path/to/earlier_work'), ('/Users/mz/.venvs/siclink/bin/python', 'python'), ('/Volumes/pics/kaggle', '/path/to'), ('/Users/mz', '~')): t = t.replace(a, b)
            z.writestr(name, t)
            n += 1
        z.writestr('LICENSE_APACHE2_for_v10_architectures.txt', Path('/Volumes/pics/kaggle/CASMI/tmp/claude-501/s/677904301948/scratchpad/v10/code_bundle/LICENSE_APACHE2.txt').read_text())
    print('source files', n, 'MB', round(out.stat().st_size / 1e6, 2))


SECRET = re.compile(r'KGAT_|"key"\s*:\s*"[0-9a-f]{32}"|sk-[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|BEGIN [A-Z ]*PRIVATE KEY|rpa_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|[a-z0-9._]+@(gmail|outlook|yahoo)\.com')


if __name__ == '__main__':
    D, t3, s1, s2, chain, reh, gen, c1, c2 = sys.argv[1:]
    D = Path(D)
    D.mkdir(parents=True, exist_ok=True)
    z = np.load(OUT / f'imgs_{reh}.npz')
    c1, c2 = (float(z['cuts'][k]) if c == 'auto' else float(c) for k, c in enumerate((c1, c2)))
    suf, cut = dict(mice1=s1, mice2=s2), dict(mice1=float(c1), mice2=float(c2))
    net = Net(v2=True).to(DEV)
    net.load_state_dict(torch.load(X2 / f'synth_{gen}_sd0.pt', map_location=DEV))
    net.eval()
    B = Basis(True)
    J = np.load(OUT / f'joint_{chain}.npz')
    ps = np.stack([np.load(OUT / f'passes_{t3}_{m}.npz')[f'post{j}'] for m in M for j in range(1, 5)])  # [recording, character, trial, pass]
    np.savez_compressed(D / 'order.npz', next_character=J['j'].astype('i2'), certainty=J['p'].astype('f2'), pass_of_trial=ps.argmax(3).astype('i1'), pass_certainty=ps.max(3).astype('f2'))
    ref = {}
    a2, a3 = {}, {}
    for m in M:
        R = np.load(OUT / f'groups_{m}_5{suf[m]}.npz')['R']
        ids = np.load(OUT / f'ev_{m}_5.npz')['ids'].astype(str)
        assert R.shape == (G, G) and len(ids) == G and all(i.startswith('test_task2') for i in ids)
        t, p = sparse(R)
        a2 |= {m + '_ids': ids, m + '_top': t, m + '_p': p}
        P = dense(t, p)
        ref |= dict(zip(ids, draw(P, net, B, cut[m])))
        print(f'Task 2 {m}: certainty {P.max(1).mean():.3f}, plain {np.mean(P.max(1) >= cut[m]):.1%}, distinct {len(set(P.argmax(1)))}, kept by the top {TOP}: {np.take_along_axis(R / R.sum(1, keepdims=True), t.astype(int), 1).sum(1).mean():.4f}', flush=True)
        for j in range(1, 5):
            R = np.load(OUT / f'ctx_{t3}_{m}_{j}.npy').astype('f4')
            assert R.shape == (G, G), 'the real decode has no hidden rows'
            ids = np.array([str(i) for i in ids_of(m, j - 1)])
            t, p = sparse(R)
            a3 |= {f'{m}_session{j}_ids': ids, f'{m}_session{j}_top': t, f'{m}_session{j}_p': p}
            P = dense(t, p)
            ref |= dict(zip(ids, draw(P, net, B, cut[m])))
            print(f'Task 3 {m} session {j}: certainty {P.max(1).mean():.3f}, plain {np.mean(P.max(1) >= cut[m]):.1%}, distinct {len(set(P.argmax(1)))}', flush=True)
    np.savez_compressed(D / 'order_answers_task2.npz', **a2)
    np.savez_compressed(D / 'order_answers_task3.npz', **a3)
    z = np.load(OUT.parent / 'exp257_t1_clean/t1_order.npz')      # Task 1: EXP257 + the shared order (EXP259), no outside answers
    g, a1 = z['images'], dict(images=z['images'], chars=z['chars'])
    assert g.shape == (340, 64, 64) and set(np.unique(g)) == {0, 255}
    for r, (m, j) in enumerate([(m, j) for m in M for j in range(1, 5)]):
        ids = np.load(DATA1 / f'test/task1/{m}/session{j}.npz')['sample_ids'].astype(str)
        assert sorted(z['top'][r]) == list(range(340)) and all(i.startswith('test_task1') for i in ids)
        a1 |= {f'{m}_session{j}_ids': ids, f'{m}_session{j}_p': z['post'][r].astype('f2'), f'{m}_session{j}_choice': z['top'][r].astype('i2')}
        ref |= dict(zip(ids, g[z['top'][r]]))
    np.savez_compressed(D / 'answers_task1.npz', **a1)
    order = [f'test_{t}_pic{i}' for t, n in (('task1', 2720), ('task2', 5496), ('task3', 21984)) for i in range(n)]
    assert set(order) == set(ref)
    np.savez_compressed(D / 'reference.npz', images=np.stack([ref[i] for i in order]))
    z = np.load(OUT / f'imgs_{reh}.npz')  # official scores of the hidden trials, written by imgs.py
    rows, at, dec = [], 0, np.load(X2 / 'table2.npy').astype('f4')
    for m in M:
        for j in range(1, 5):
            h = hidden(m, j)
            q = np.load(OUT / f'ctx_{reh}_{m}_{j}.npy').astype('f4')[G:]
            o = np.load(X2 / f'post_f_all3_{m}_{j-1}.npy').astype('f4')[h]
            k = slice(at, at + len(h))
            at += len(h)
            rows.append(dict(recording=f'mouse {m[-1]} session {j}', named_right=float((q.argmax(1) == h).mean()), ocf=float(np.where(z['mx'][k] < cut[m], z['s'][k], z['g'][k]).mean()), ocf_picture_only=float(dec[(o @ dec.T).argmax(1), h].mean())))
    mean = {k: float(np.mean([r[k] for r in rows])) for k in ('named_right', 'ocf', 'ocf_picture_only')}
    rows.append(dict(recording='mean', **mean))
    (D / 'rehearsal.json').write_text(json.dumps(dict(title='Hidden Task 3 style trials, 549 per recording', rows=rows, draw_below_certainty=[cut[m] for m in M],
        note='OCF: official scorer on the images drawn as below. "Picture only": our decoders without the order, best character, approximate scorer.'), indent=1))
    torch.save({k: v.cpu() for k, v in net.state_dict().items()}, D / 'generator.pt')
    np.save(D / 'similarity.npy', np.load(X2 / 'table2.npy').astype('f2'))
    code(D / 'source_code.zip')
    H = {f.name: dict(bytes=f.stat().st_size, sha256=hashlib.sha256(f.read_bytes()).hexdigest()) for f in sorted(D.iterdir()) if not f.name.startswith('._') and f.name not in ('MANIFEST.json', 'dataset-metadata.json', 'README.md')}
    (D / 'MANIFEST.json').write_text(json.dumps(H, indent=1))
    print('rehearsal', {k: round(v, 3) for k, v in mean.items()}, '| MB', round(sum(v['bytes'] for v in H.values()) / 1e6, 1))
