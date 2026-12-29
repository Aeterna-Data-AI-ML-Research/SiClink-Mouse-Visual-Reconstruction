"""EXP256-261: input files of the four-task notebook (kaggle_kernels/siclink-four-tasks/four_tasks.py). No competition file and no competition picture goes in.

  pack4.py out_dir task3_mouse1,task3_mouse2 passes order task2_suffix_mouse2 rehearsal_mouse1,rehearsal_mouse2 images task4_mouse1.npz,task4_mouse2.npz
      task3_*      ctx_{name}_{mouse}_{1..4}.npy of the real decode (2,748 rows: Task 3 trials in file order)
      passes       passes_{passes}_{mouse}.npz;   order: joint_{order}.npz;   images: imgs_{images}.npz, official scores of the hidden trials (imgs2.py)"""
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path
import numpy as np
sys.path.insert(0, '../exp252_neuroclip_t3')
from nce import OUT
from final import ids_of
from imgs import X2, G, M, TOP, hidden, sparse, dense

U = Path('/Volumes/pics/kaggle/SiClink/Untitled')
A = Path('/Volumes/pics/kaggle/SiClink/wt-o3q3w6')
T6 = U / 'data/raw/task4_release_2026-12-25/siclink_competition_files/siclink_chinese_character_decoding_dataset'
SECRET = re.compile(r'KGAT_|"key"\s*:\s*"[0-9a-f]{32}"|sk-[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|BEGIN [A-Z ]*PRIVATE KEY|rpa_[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|[a-z0-9._]+@(gmail|outlook|yahoo)\.com')
DROP = {'publish.sh', 'republish.sh', 'publish6.sh', 'after.sh', 'build.sh', 'build4.sh', 'build5.sh', 'build6.sh', 'build7.sh', 'private10.sh', 'private11.sh', 'pack7.py', 'publish7.sh', 'private8.sh', 'private9.sh', 'publish7.sh', 'pack5.py', 'RESEARCH_LOG.md', 'verify_csv.py', 'verify4.py', 'pack.py', 'pack4.py', 'env.sh', 'SETUP_5060_PC.md', 'sign_put.py', 'exp70_controller.sh', 'sprint_controller.sh'}


def choose(P, S):
    """the likeliest character above 50% certainty, otherwise the one with the best expected score. P: float64 [trials, characters]"""
    c = P.argmax(1)
    k = np.flatnonzero(P.max(1) <= .5)
    for i in range(0, len(k), 512):
        c[k[i:i + 512]] = (P[k[i:i + 512]] @ S.T).argmax(1)
    return c


def full(t, p):
    P = np.zeros((len(t), G))
    np.put_along_axis(P, t.astype(int), p.astype('f8'), 1)
    return P / P.sum(1, keepdims=True)


def code(out, guide):
    F = [(f, f'this_work/{f.relative_to(A)}') for d in ('exp251_presentation_order', 'exp252_neuroclip_t3', 'exp253_shared_time', 'exp254_t1_cross_session', 'exp255_t1_gallery', 'exp256_order_v2', 'exp257_t1_clean', 'exp259_overnight', 'exp260_task4', 'exp261_t3', 'exp262_new', 'exp263_clock', 'exp271_parts') for f in (A / 'scripts' / d).rglob('*')]
    F += [(f, f'earlier_work/{f.relative_to(U)}') for d in ('siclink', 'scripts', 'fab', 'runs/exp227_cleanroom_t1', 'runs/exp206_215', 'runs/exp232_235', 'runs/exp241_245', 'configs') for f in (U / d).rglob('*')]
    n = 0
    with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
        for f, name in sorted(F, key=lambda q: q[1]):
            if f.suffix not in ('.py', '.sh', '.md', '.yaml') or f.name.startswith('._') or '__pycache__' in name or f.name in DROP or not f.is_file() or f.stat().st_size > 400_000: continue
            if '/exp260_task4/cloud/' in name: continue      # renting and guarding the machine, nothing about the method
            if name.startswith('earlier_work/scripts/') and not re.search(r'exp(32|70|192|206|227)(?!\d)', f.name): continue
            t = f.read_text(errors='replace')
            if SECRET.search(t):
                print('left out, looks like a credential:', name)
                continue
            for a, b in ((str(A), '/path/to/this_work'), (str(U), '/path/to/earlier_work'), ('/Users/mz/.venvs/siclink/bin/python', 'python'), ('/Volumes/pics/kaggle', '/path/to'), ('/Users/mz', '~')): t = t.replace(a, b)
            t = re.sub(r'/path/to/CASMI/tmp/claude-501/[^\s\'"]*?scratchpad', '/path/to/scratch', t).replace('/Volumes/pics', 'an external disk')
            if re.search(r'claude-501|/Users/|/Volumes/', t):
                print('left out, machine paths:', name)
                continue
            z.writestr(name, t)
            n += 1
        z.writestr('LICENSE_APACHE2_for_v10_architectures.txt', Path('/Volumes/pics/kaggle/CASMI/tmp/claude-501/s/677904301948/scratchpad/v10/code_bundle/LICENSE_APACHE2.txt').read_text())
        z.writestr('HOW_TO_RUN.md', Path(guide).read_text())
    print('source files', n + 2, 'MB', round(out.stat().st_size / 1e6, 2))


if __name__ == '__main__':
    D, t3, passes, chain, s2, reh, images, t4 = sys.argv[1:]
    D, t3, reh, t4 = Path(D), t3.split(','), reh.split(','), t4.split(',')
    D.mkdir(parents=True, exist_ok=True)
    S = np.load(X2 / 'table2.npy').astype('f2')
    np.save(D / 'similarity.npy', S)
    S = S.astype('f8')
    J = np.load(OUT / f'joint_{chain}.npz')
    ps = np.stack([np.load(OUT / f'passes_{passes}_{m}.npz')[f'post{j}'] for m in M for j in range(1, 5)])
    np.savez_compressed(D / 'order.npz', next_character=J['j'].astype('i2'), certainty=J['p'].astype('f2'), pass_of_trial=ps.argmax(3).astype('i1'), pass_certainty=ps.max(3).astype('f2'))
    ref, a2, a3 = {}, {}, {}
    for m, name, suf in zip(M, t3, ('', s2)):
        R = np.load(OUT / f'groups_{m}_5{suf}.npz')['R']
        ids = np.load(OUT / f'ev_{m}_5.npz')['ids'].astype(str)
        assert R.shape == (G, G) and len(ids) == G and all(i.startswith('test_task2') for i in ids)
        t, p = sparse(R)
        a2 |= {m + '_ids': ids, m + '_top': t, m + '_p': p}
        P = full(t, p)
        ref |= dict(zip(ids, choose(P, S)))
        print(f'Task 2 {m}: certainty {P.max(1).mean():.3f}, distinct {len(set(P.argmax(1)))}, kept by the top {TOP}: {np.take_along_axis(R / R.sum(1, keepdims=True), t.astype(int), 1).sum(1).mean():.4f}', flush=True)
        for j in range(1, 5):
            R = np.load(OUT / f'ctx_{name}_{m}_{j}.npy').astype('f4')
            assert R.shape == (G, G), 'the real decode has no hidden rows'
            ids = np.array([str(i) for i in ids_of(m, j - 1)])
            t, p = sparse(R)
            a3 |= {f'{m}_session{j}_ids': ids, f'{m}_session{j}_top': t, f'{m}_session{j}_p': p}
            P = full(t, p)
            ref |= dict(zip(ids, choose(P, S)))
            print(f'Task 3 {m} session {j}: certainty {P.max(1).mean():.3f}, distinct {len(set(P.argmax(1)))}', flush=True)
    np.savez_compressed(D / 'order_answers_task2.npz', **a2)
    np.savez_compressed(D / 'order_answers_task3.npz', **a3)
    z = np.load(OUT.parent / 'exp257_t1_clean/t1_order.npz')
    g, a1 = z['images'], dict(images=z['images'], chars=z['chars'])
    assert g.shape == (340, 64, 64) and set(np.unique(g)) == {0, 255}
    for r, (m, j) in enumerate([(m, j) for m in M for j in range(1, 5)]):
        ids = np.load(U / f'data/official_dataset/test/task1/{m}/session{j}.npz')['sample_ids'].astype(str)
        assert sorted(z['top'][r]) == list(range(340)) and all(i.startswith('test_task1') for i in ids)
        a1 |= {f'{m}_session{j}_ids': ids, f'{m}_session{j}_p': z['post'][r].astype('f2'), f'{m}_session{j}_choice': z['top'][r].astype('i2')}
        ref |= dict(zip(ids, z['top'][r]))
    np.savez_compressed(D / 'answers_task1.npz', **a1)
    order = [f'test_{t}_pic{i}' for t, n in (('task1', 2720), ('task2', 5496), ('task3', 21984)) for i in range(n)]
    assert set(order) == set(ref) and len(ref) == 30200
    np.savez_compressed(D / 'reference.npz', character=np.array([ref[i] for i in order], 'i2'))

    # Task 4: our own drawings, matched by sample id
    pic = np.load(U / 'data/official_dataset/train/pictures.npz')['images'] >= 128
    known = {q.tobytes() for q in pic} | {q.tobytes() for q in g >= 128}
    ids4, im4 = [], []
    for k, (m, f) in enumerate(zip(M, t4)):
        z = np.load(f)
        want = np.load(next((T6 / 'test').rglob(f'{m}/session6.npz')))
        want = want['sample_ids' if 'sample_ids' in want.files else 'sample_id'].astype(str)
        want = sorted(set(want), key=lambda s: int(s.split('pic')[1]))
        i, x = z['ids'].astype(str), z['images']
        assert sorted(i, key=lambda s: int(s.split('pic')[1])) == want == [f'test_task4_pic{q}' for q in range(300 * k, 300 * k + 300)], 'ids do not belong to this mouse'
        assert x.shape == (300, 64, 64) and x.dtype == np.uint8 and (x.max((1, 2)) >= 128).all() and len({q.tobytes() for q in x}) == 300
        print('  drawings that equal a known character:', sum((q >= 128).tobytes() in known for q in x))
        ids4.append(i); im4.append(x)
        print(f'Task 4 {m}: {Path(f).name}, ink {(x / 255).mean():.3f}, expected-score start {float(z["top"].mean()):.3f}')
    np.savez_compressed(D / 'answers_task4.npz', ids=np.concatenate(ids4), images=np.concatenate(im4))

    z = np.load(OUT / f'imgs_{images}.npz')
    rows, at, dec = [], 0, np.load(X2 / 'table2.npy').astype('f4')
    for m, name in zip(M, reh):
        for j in range(1, 5):
            h = hidden(m, j)
            q = dense(*sparse(np.load(OUT / f'ctx_{name}_{m}_{j}.npy')[G:]))
            o = np.load(X2 / f'post_f_all3_{m}_{j-1}.npy').astype('f4')[h]
            k = slice(at, at + len(h))
            assert (z['T'][k] == h).all() and (z['A'][k] == choose(q.astype('f8'), S)).mean() > .995
            at += len(h)
            rows.append(dict(recording=f'mouse {m[-1]} session {j}', named_right=float((q.argmax(1) == h).mean()), ocf=float(z['g'][k].mean()), ocf_picture_only=float(dec[(o @ dec.T).argmax(1), h].mean())))
    rows.append(dict(recording='mean', **{k: float(np.mean([r[k] for r in rows])) for k in ('named_right', 'ocf', 'ocf_picture_only')}))
    four = [dict(step='Version of December 25 (its settings were chosen on these same characters)', mouse1=38.0, mouse2=30.5),
            dict(step='Version of December 26 (settings chosen on other characters)', mouse1=38.9, mouse2=30.2),
            dict(step='+ rare characters, four starts for mouse 2 (kept because of this test)', mouse1=40.8, mouse2=31.4)]
    (D / 'rehearsal.json').write_text(json.dumps(dict(title='Hidden Task 3 style trials, 549 per recording', rows=rows, note='OCF: official scorer. "Picture only": our decoders without the order, best character, approximate scorer.',
        task4_title='Task 4 style test: 343 training characters kept out of every model, official scorer', task4=four, task4_note='5 repeats per character here, 20 in the real task. On 344 other characters, used for no choice, the settings of December 25 score 35.1 / 27.9 and the new drawing step 37.4 / 30.9 (before the wider practice set), so we expect a real gain of 2 to 3 points. Drawings of this kind score about 12 against other characters.'), indent=1))
    code(D / 'source_code.zip.bin', A / 'kaggle_kernels/siclink-private-entry/HOW_TO_RUN.md')
    print('rehearsal', {k: round(v, 3) for k, v in rows[-1].items() if k != 'recording'}, '| MB', round(sum(f.stat().st_size for f in D.iterdir()) / 1e6, 1))
