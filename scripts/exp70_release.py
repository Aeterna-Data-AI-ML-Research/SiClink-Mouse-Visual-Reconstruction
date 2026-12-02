"""Gate, full Task 3 refit, and verified local packaging."""
import ast
import base64
import csv
import hashlib
import io
import json
import os
import tempfile
import zipfile
import zlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from scripts.exp70_union_reranker import (
    OUT, RUNS, episodes, load_paths, posterior, prepare_stimuli, ranker,
    read_recording, rescore, train_model,
)
from scripts.exp40_portable import corrected_utility, pair_utility_matrix
from siclink.paths import ALLOW_KAGGLE_SUBMIT
from sources.kaggle_submission_adapter.convert_to_kaggle import convert

ROOT = RUNS.parent
SOURCE = ROOT/'submissions/exp32_wnxbrsth'
DEST = ROOT/'submissions/exp70_union_reranker'
MODELS = ROOT/'models/exp70_union_reranker'


def gate():
    champ = json.loads((RUNS/'autoresearch/CHAMPION.json').read_text())
    previous = json.loads((RUNS/'exp32_overnight/release_scores.json').read_text())
    rows = []
    for fold in (0,1):
        ref = [max([champ['floors'][f'fold{fold}'][t]]+
                   [s[f'fold{fold}'] or s['ocf_2fold'] for key,s in champ['slots'].items()
                    if key.startswith(t+'/')]) for t in ('S1','S2','S3')]
        prior = previous[str(fold)]['candidate']
        with np.load(OUT/f'f{fold}_mice1.npz') as a, np.load(OUT/f'f{fold}_mice2.npz') as b:
            for data in (a,b):
                assert len(data['score'])==7224
            scores = prior[:2]+[float(np.r_[a['score'],b['score']].mean(dtype='d'))]
        summary = json.loads((OUT/f'f{fold}.json').read_text())['ocf_vs_base']
        gain = np.mean(scores)-max(np.mean(ref),champ['equal_mean_2fold'])
        z = gain/((100/np.sqrt(339)+200/np.sqrt(2407))/3)
        assert min(np.subtract(scores,ref))>=0 and gain>=.30 and z>=2.5
        assert summary['delta_mean']>=.30 and summary['z']>=2.5
        rows.append(dict(fold=fold,upper_reference=ref,scores=scores,equal_mean_gain_lower=gain,
                         z_lower=z,paired_task3_vs_46_5=summary))
    (OUT/'promotion_gate.json').write_text(json.dumps(rows,indent=2))


def full_refit():
    import joblib
    root = load_paths().official
    released = json.loads((RUNS/'exp32_overnight/local_package.json').read_text())
    path = ROOT/'notebooks/exp32_latency_reconstruction.ipynb'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==released['notebook_sha256']
    assert hashlib.sha256((SOURCE/'kaggle_submission.zip').read_bytes()).hexdigest()==released['archive_sha256']
    cells = json.loads(path.read_text())['cells']
    def payload(i):
        return base64.b64decode(ast.literal_eval(''.join(cells[i]['source']).splitlines()[0].split('=',1)[1].strip()))
    with np.load(io.BytesIO(payload(13))) as z:
        forest = dict(z)
    with np.load(io.BytesIO(payload(14))) as z:
        correction = dict(z)
    candidates = np.unpackbits(np.frombuffer(zlib.decompress(payload(18)),dtype='B')).reshape(340,64,64)*255
    pix = ((np.load(root/'train/pictures.npz')['images']>=128)*255).astype('B')
    n = len(pix)
    ink = pix.reshape(n,16,4,16,4).mean((2,4)).reshape(n,-1).astype('f')
    ink -= ink.mean(0)
    ink /= np.maximum(np.linalg.norm(ink,axis=1,keepdims=True),1e-8)
    ink = torch.from_numpy(ink*16)
    kernel,_ = prepare_stimuli(pix,candidates)
    utility = corrected_utility(pair_utility_matrix(pix,forest),correction)
    catalog = json.loads((root/'catalog.json').read_text())['blocks']
    predictions = {}
    MODELS.mkdir(exist_ok=True)
    for mouse in ('mice1','mice2'):
        def blocks(role):
            return sorted([e for e in catalog if e['mouse']==mouse and
                           e.get('task' if role=='task3' else 'split')==role],key=lambda e:e['session'])
        train_entries,test_entries = blocks('train'),blocks('task3')
        assert [b['session'] for b in train_entries]==[b['session'] for b in test_entries]
        train = [read_recording(root,e)[0] for e in train_entries]
        test = [read_recording(root,e) for e in test_entries]
        assert len(train)==4 and all(x.shape[:2]==(2748,4) for x in train)
        seed = 690+int(mouse[-1])
        rerank = ranker(train,kernel,ink,seed+1000)
        net,losses = train_model(train,kernel,ink,seed)
        joblib.dump(rerank,MODELS/f'{mouse}_reranker.joblib')
        torch.save(net.state_dict(),MODELS/f'{mouse}_retriever.pt')
        checks = []
        with zipfile.ZipFile(SOURCE/'submission.zip') as original:
            for (q,g,base),(_,ids) in zip(episodes(train,[x for x,_ in test],kernel),test):
                with torch.no_grad():
                    other = posterior(net(q,g,ink).numpy(),.36)
                revised,_ = rescore(rerank,base,other,q.numpy(),g.numpy())
                old = pix[np.argmax(base@utility.T,axis=1)]
                new = np.argmax(revised@utility.T,axis=1)
                for row,sid in enumerate(ids.astype(str)):
                    with Image.open(io.BytesIO(original.read(f'task3/{sid}.png'))) as image:
                        np.testing.assert_array_equal(old[row],np.asarray(image))
                    assert sid not in predictions
                    predictions[sid] = int(new[row])
                checks.append(len(ids))
        np.savez_compressed(OUT/f'refit_{mouse}.npz',ids=np.concatenate([ids.astype(str) for _,ids in test]),
                            glyphs=[predictions[str(k)] for _,ids in test for k in ids],losses=losses)
        print('Refit and baseline parity',mouse,checks,flush=True)
    assert len(predictions)==21984
    return predictions,pix


def package(pred,pix):
    with tempfile.TemporaryDirectory(dir=DEST.parent) as temp:
        temp = Path(temp)
        raw = temp/'submission.zip'
        with zipfile.ZipFile(SOURCE/raw.name) as src, zipfile.ZipFile(raw,'x',zipfile.ZIP_DEFLATED) as dest:
            for name in src.namelist():
                sid = Path(name).stem
                if name.startswith('task3/'):
                    stream = io.BytesIO()
                    Image.fromarray(pix[pred[sid]]).save(stream,format='PNG')
                    data = stream.getvalue()
                else:
                    data = src.read(name)
                dest.writestr(name,data)
        archive = temp/'kaggle_submission.zip'
        convert(raw,archive)
        def read_csv(path):
            with zipfile.ZipFile(path) as z:
                rows=list(csv.DictReader(io.TextIOWrapper(z.open('submission.csv'))))
            result={r['sample_id']:r['prediction'] for r in rows}
            assert len(result)==len(rows)==30200
            return result
        old,new = read_csv(SOURCE/archive.name),read_csv(archive)
        assert old.keys()==new.keys()
        counts = {}
        for sid,data in new.items():
            t = sid.split('_')[1]
            if t=='task3':
                with Image.open(io.BytesIO(base64.b64decode(data,validate=True))) as image:
                    assert image.mode=='L' and image.size==(64,64)
                    np.testing.assert_array_equal(image,pix[pred[sid]])
            else:
                assert data==old[sid]
            counts[t]=counts.get(t,0)+1
        assert counts==dict(task1=2720,task2=5496,task3=21984)
        changed=sum(old[k]!=new[k] for k in new)
        assert changed>0 and not DEST.exists()
        info=dict(counts=counts,changed_task3=changed,sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                  training_trials=87936,source=str(SOURCE),uploaded=False)
        temp.rename(DEST)
        (OUT/'local_package.json').write_text(json.dumps(info,indent=2))
        print(info,flush=True)


if __name__=='__main__':
    assert ALLOW_KAGGLE_SUBMIT is False and not DEST.exists()
    torch.set_num_threads(4)
    gate()
    package(*full_refit())
